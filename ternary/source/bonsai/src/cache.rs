//! Packed weights on disk, so that a start neither packs nor checks them again.
//!
//! A cache is made once: every matrix is packed, `proved_ptq1::are_packed` compares each weight and scale with the file's
//! blocks, or with those that `planes` made for the draft layer, and only then are the words hashed and written. The cache names the SHA-256 of the whole GGUF file. A later start
//! compares the file's size and its header's hash with the cache's, and hashes every word. It keeps all of them but the
//! embedding's, which come last: `Embedding` reads a panel of those from the cache whenever a token needs it.

use crate::gguf::{Gguf, read_up_to};
use crate::model::{Matrix, Model, Source, order_convolutions};
use crate::planes;
use crate::sha256::{PARTS_WORDS, Sha256, digest_parts, digest_words, hexadecimal};
use proved_ptq1::{BLOCK_WEIGHTS, BLOCK_WORDS, PANEL_ROWS, are_packed, pack};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::thread;

/// Words whose first one lies at a multiple of 64 bytes.
pub struct Aligned {
    words: Vec<u32>,
    start: usize,
    length: usize,
}

impl Aligned {
    pub fn new(length: usize) -> Aligned {
        let words = vec![0u32; length + 16];
        let start = (64 - words.as_ptr().addr() % 64) % 64 / 4;
        Aligned { words, start, length }
    }

    pub fn all(&self) -> &[u32] {
        &self.words[self.start..self.start + self.length]
    }

    pub fn all_mut(&mut self) -> &mut [u32] {
        &mut self.words[self.start..self.start + self.length]
    }
}

/// Where the packed words are that a start doesn't keep.
#[derive(Clone)]
pub struct Rest {
    path: String,
    /// Where word 0 of all packed ones is in the cache.
    offset: u64,
}

/// One thread's way to the embedding's panels.
pub struct Embedding {
    file: File,
    offset: u64,
    bytes: Vec<u8>,
}

impl Embedding {
    pub fn new(rest: &Rest) -> Embedding {
        match open_at(&rest.path, 0) {
            Ok(file) => Embedding { file, offset: rest.offset, bytes: Vec::new() },
            Err(problem) => panic!("{problem}"),
        }
    }

    /// Reads the packed words from `start` on.
    pub fn read(&mut self, start: usize, to: &mut [u32]) {
        if self.file.seek(SeekFrom::Start(self.offset + start as u64 * 4)).is_err() || read_words(&mut self.file, &mut self.bytes, to).is_err() {
            panic!("the cache has no embedding any more");
        }
    }
}

pub struct Weights {
    /// The packed words before `Model::resident_words`.
    pub packed: Aligned,
    pub rest: Rest,
    pub floats: Vec<f32>,
    /// The tokens of the rows of the draft layer's head.
    pub draft_ids: Vec<u32>,
    /// The SHA-256 of the GGUF file that they come from.
    pub source: String,
}

const MAGIC: u32 = 0x3157_4250;
const VERSION: u32 = 3;
/// The magic number, the version, the counts of words and floats, the file's size, the count of draft tokens, and three digests: the file's, its
/// header's and the one of all parts.
const HEAD_WORDS: usize = 32;

fn words_of(bytes: &[u8], to: &mut [u32]) {
    for (word, bytes) in to.iter_mut().zip(bytes.chunks_exact(4)) {
        *word = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
    }
}

fn read_words(file: &mut File, bytes: &mut Vec<u8>, to: &mut [u32]) -> Result<(), String> {
    bytes.resize(to.len() * 4, 0);
    if file.read_exact(bytes).is_err() {
        return Err("a file ends too early".to_string());
    }
    words_of(bytes, to);
    Ok(())
}

fn open_at(path: &str, offset: u64) -> Result<File, String> {
    let Ok(mut file) = File::open(path) else { return Err(format!("{path} can't be opened")) };
    match file.seek(SeekFrom::Start(offset)) {
        Ok(_) => Ok(file),
        Err(_) => Err(format!("{path} is too short")),
    }
}

/// The digest of the header, whose words end in zeros.
fn digest_header(file: &Gguf) -> [u32; 8] {
    let count = file.bytes.len().div_ceil(4).div_ceil(PARTS_WORDS) * PARTS_WORDS;
    let mut words = vec![0u32; count];
    words_of(&file.bytes, &mut words);
    let whole = file.bytes.len() / 4;
    for (place, byte) in file.bytes[whole * 4..].iter().enumerate() {
        words[whole] |= (*byte as u32) << (8 * place);
    }
    let mut all = vec![file.bytes.len() as u32];
    for part in words.chunks_exact(PARTS_WORDS) {
        for digest in digest_parts(part) {
            all.extend_from_slice(&digest);
        }
    }
    digest_words(&all)
}

/// The digests of the parts of some words. Zeros fill the last eight parts.
fn digests_of(words: &[u32]) -> Vec<u32> {
    let mut all = Vec::new();
    for part in words.chunks(PARTS_WORDS) {
        let digests = if part.len() == PARTS_WORDS {
            digest_parts(part)
        } else {
            let mut filled = part.to_vec();
            filled.resize(PARTS_WORDS, 0);
            digest_parts(&filled)
        };
        for digest in digests {
            all.extend_from_slice(&digest);
        }
    }
    all
}

/// The PTQ1_0 blocks of a panel of a plane.
fn read_panel(file: &mut File, bytes: &mut Vec<u8>, matrix: &Matrix, plane: usize, panel: usize, given: &Given, blocks: &mut [u32]) -> Result<(), String> {
    let row_words = matrix.groups * BLOCK_WORDS;
    let seek = |file: &mut File, place: usize| match file.seek(SeekFrom::Start(matrix.offset + place as u64)) {
        Ok(_) => Ok(()),
        Err(_) => Err(format!("{} isn't in the file", matrix.name)),
    };
    match matrix.source {
        Source::Ternary => {
            seek(file, panel * PANEL_ROWS * row_words * 4)?;
            read_words(file, bytes, blocks)
        }
        Source::TernaryRows => {
            for (row, blocks) in blocks.chunks_exact_mut(row_words).enumerate() {
                seek(file, given.draft_ids[panel * PANEL_ROWS + row] as usize * row_words * 4)?;
                read_words(file, bytes, blocks)?;
            }
            Ok(())
        }
        Source::Dense(kind) => {
            let weights = matrix.groups * BLOCK_WEIGHTS;
            let row_bytes = planes::row_bytes(kind, weights);
            let signs = given.model.signs_for(weights);
            let signs = &given.floats[signs.start..signs.start + signs.length];
            bytes.resize(PANEL_ROWS * row_bytes, 0);
            seek(file, panel * PANEL_ROWS * row_bytes)?;
            if file.read_exact(bytes).is_err() {
                return Err("a file ends too early".to_string());
            }
            for (bytes, blocks) in bytes.chunks_exact(row_bytes).zip(blocks.chunks_exact_mut(row_words)) {
                planes::blocks_of_row(kind, bytes, signs, given.model.config.transform, plane, matrix.planes, blocks);
            }
            Ok(())
        }
    }
}

/// What packing starts from, besides the file's matrices.
struct Given<'a> {
    model: &'a Model,
    floats: &'a [f32],
    draft_ids: &'a [u32],
}

/// Packs one thread's words, from `start` among all of them, and checks each panel against its blocks.
fn pack_part(path: &str, given: &Given, start: usize, to: &mut [u32]) -> Result<Vec<u32>, String> {
    let mut file = open_at(path, 0)?;
    let mut bytes = Vec::new();
    for matrix in &given.model.matrices {
        let size = matrix.panel_words();
        let mut blocks = vec![0u32; PANEL_ROWS * matrix.groups * BLOCK_WORDS];
        for index in 0..matrix.planes * matrix.panels {
            let at = matrix.start + index * size;
            // A panel belongs to the thread that has its first word. The threads' parts begin between panels.
            if at < start || at >= start + to.len() {
                continue;
            }
            read_panel(&mut file, &mut bytes, matrix, index / matrix.panels, index % matrix.panels, given, &mut blocks)?;
            let packed = &mut to[at - start..at - start + size];
            pack(&blocks, packed, matrix.groups);
            if !are_packed(&blocks, packed, 1, matrix.groups) {
                return Err(format!("{} was packed wrong, or a scale isn't finite", matrix.name));
            }
        }
    }
    Ok(digests_of(to))
}

/// The draft layer's tokens in order: those that a file lists, and as many of the first others as there is room for.
fn read_draft_ids(path: &str, model: &Model) -> Result<Vec<u32>, String> {
    let mut is_in = vec![false; model.config.vocabulary];
    let mut count = 0;
    if !path.is_empty() && model.draft_tokens > 0 {
        let Ok(text) = std::fs::read_to_string(path) else { return Err(format!("{path} can't be read")) };
        for word in text.split_whitespace() {
            match word.parse::<usize>() {
                Ok(id) if id < is_in.len() => {
                    if !is_in[id] && count < model.draft_tokens {
                        is_in[id] = true;
                        count += 1;
                    }
                }
                _ => return Err(format!("{path} has something else than tokens")),
            }
        }
    }
    let mut ids = Vec::new();
    for (id, is_in) in is_in.iter().enumerate() {
        if *is_in || count < model.draft_tokens {
            count += usize::from(!*is_in);
            ids.push(id as u32);
        }
    }
    Ok(ids)
}

/// Where each thread's words of the first `words` start: at a multiple of eight parts, which is one of panels too if
/// `is_packing`.
fn starts(model: &Model, words: usize, threads: usize, is_packing: bool) -> Vec<usize> {
    let mut all = vec![0];
    for thread in 1..threads {
        let wanted = words * thread / threads / PARTS_WORDS * PARTS_WORDS;
        all.push(if is_packing { first_shared(model, wanted) } else { wanted });
    }
    all.push(words);
    all
}

/// The first place from `wanted` on where both eight parts and a panel begin.
fn first_shared(model: &Model, wanted: usize) -> usize {
    let mut at = wanted;
    while at < model.words {
        for matrix in &model.matrices {
            if at >= matrix.start && at < matrix.start + matrix.planes * matrix.plane_words() && (at - matrix.start) % matrix.panel_words() == 0 {
                return at;
            }
        }
        at += PARTS_WORDS;
    }
    model.words
}

fn read_floats(path: &str, file: &Gguf, model: &Model) -> Result<Vec<f32>, String> {
    let mut floats = model.signs_of(file)?;
    let mut bytes = Vec::new();
    for tensor in &model.tensors {
        let mut words = vec![0u32; if tensor.is_short { tensor.length.div_ceil(2) } else { tensor.length }];
        read_words(&mut open_at(path, tensor.offset)?, &mut bytes, &mut words)?;
        for index in 0..tensor.length {
            let word = if !tensor.is_short { words[index] } else if index % 2 == 0 { words[index / 2] << 16 } else { words[index / 2] & 0xffff_0000 };
            floats.push(f32::from_bits(word));
        }
    }
    order_convolutions(model, &mut floats);
    Ok(floats)
}

pub fn digest_file(path: &str) -> Result<[u32; 8], String> {
    let mut file = open_at(path, 0)?;
    let mut hash = Sha256::new();
    let mut bytes = Vec::new();
    loop {
        bytes.clear();
        read_up_to(&mut file, &mut bytes, 1 << 20)?;
        if bytes.is_empty() {
            return Ok(hash.finish());
        }
        hash.add(&bytes);
    }
}

/// Packs a model and writes its cache. `list` may be a file with the draft layer's tokens.
pub fn make(path: &str, to: &str, list: &str, file: &Gguf, model: &Model, threads: usize) -> Result<(), String> {
    let mut packed = Aligned::new(model.words);
    let floats = read_floats(path, file, model)?;
    let draft_ids = read_draft_ids(list, model)?;
    let given = Given { model, floats: &floats, draft_ids: &draft_ids };
    let starts = starts(model, model.words, threads, true);
    let mut digests = Vec::new();
    let source = thread::scope(|scope| {
        let source = scope.spawn(|| digest_file(path));
        let mut works = Vec::new();
        let mut rest = packed.all_mut();
        for thread in 0..threads {
            let (part, others) = rest.split_at_mut(starts[thread + 1] - starts[thread]);
            rest = others;
            let start = starts[thread];
            let given = &given;
            works.push(scope.spawn(move || pack_part(path, given, start, part)));
        }
        for work in works {
            digests.push(work.join().unwrap());
        }
        source.join().unwrap()
    })?;
    let mut all = Vec::new();
    for digest in digests {
        all.extend_from_slice(&digest?);
    }
    let float_words: Vec<u32> = floats.iter().map(|x| x.to_bits()).collect();
    all.extend_from_slice(&digests_of(&float_words));
    all.extend_from_slice(&digests_of(&draft_ids));
    let mut head = vec![MAGIC, VERSION, model.words as u32, model.floats as u32, file.file_size as u32, (file.file_size >> 32) as u32, model.draft_tokens as u32, 0];
    head.extend_from_slice(&source);
    head.extend_from_slice(&digest_header(file));
    head.extend_from_slice(&digest_words(&all));
    let temporary = format!("{to}.part");
    let Ok(mut out) = File::create(&temporary) else { return Err(format!("{temporary} can't be made")) };
    let mut bytes = Vec::new();
    for words in [&head[..], &float_words[..], &draft_ids[..], packed.all()] {
        for part in words.chunks(1 << 18) {
            bytes.clear();
            for word in part {
                bytes.extend_from_slice(&word.to_le_bytes());
            }
            if out.write_all(&bytes).is_err() {
                return Err(format!("{temporary} can't be written"));
            }
        }
    }
    if out.sync_all().is_err() || std::fs::rename(&temporary, to).is_err() {
        return Err(format!("{to} can't be written"));
    }
    Ok(())
}

/// Hashes some words without keeping them.
fn hash_part(path: &str, offset: u64, mut count: usize) -> Result<Vec<u32>, String> {
    let mut file = open_at(path, offset)?;
    let (mut bytes, mut words) = (Vec::new(), Vec::new());
    let mut digests = Vec::new();
    while count > 0 {
        words.resize(count.min(PARTS_WORDS), 0);
        read_words(&mut file, &mut bytes, &mut words)?;
        digests.extend_from_slice(&digests_of(&words));
        count -= words.len();
    }
    Ok(digests)
}

/// Reads and hashes one thread's words.
fn read_part(path: &str, offset: u64, to: &mut [u32]) -> Result<Vec<u32>, String> {
    let mut file = open_at(path, offset)?;
    let mut bytes = Vec::new();
    let mut digests = Vec::new();
    for part in to.chunks_mut(PARTS_WORDS) {
        read_words(&mut file, &mut bytes, part)?;
        digests.extend_from_slice(&digests_of(part));
    }
    Ok(digests)
}

/// Reads a cache, or says why it isn't this file's.
pub fn load(from: &str, file: &Gguf, model: &Model, threads: usize) -> Result<Weights, String> {
    let mut head = vec![0u32; HEAD_WORDS];
    read_words(&mut open_at(from, 0)?, &mut Vec::new(), &mut head)?;
    if head[..7] != [MAGIC, VERSION, model.words as u32, model.floats as u32, file.file_size as u32, (file.file_size >> 32) as u32, model.draft_tokens as u32] {
        return Err(format!("{from} isn't a cache of this model"));
    }
    let mut packed = Aligned::new(model.resident_words);
    let mut float_words = vec![0u32; model.floats];
    let mut draft_ids = vec![0u32; model.draft_tokens];
    let kept = starts(model, model.resident_words, threads, false);
    let hashed = starts(model, model.words - model.resident_words, threads, false);
    let mut digests = Vec::new();
    let floats_at = (HEAD_WORDS * 4) as u64;
    let ids_at = floats_at + (model.floats * 4) as u64;
    let packed_at = ids_at + (model.draft_tokens * 4) as u64;
    let header = thread::scope(|scope| {
        let header = scope.spawn(|| digest_header(file));
        let mut works = Vec::new();
        let mut rest = packed.all_mut();
        for thread in 0..threads {
            let (part, others) = rest.split_at_mut(kept[thread + 1] - kept[thread]);
            rest = others;
            let offset = packed_at + (kept[thread] * 4) as u64;
            let (rest_offset, count) = (packed_at + ((model.resident_words + hashed[thread]) * 4) as u64, hashed[thread + 1] - hashed[thread]);
            works.push(scope.spawn(move || (read_part(from, offset, part), hash_part(from, rest_offset, count))));
        }
        let mut of_rest = Vec::new();
        for work in works {
            let (kept, hashed) = work.join().unwrap();
            digests.push(kept);
            of_rest.push(hashed);
        }
        digests.append(&mut of_rest);
        header.join().unwrap()
    });
    digests.push(read_part(from, floats_at, &mut float_words));
    digests.push(read_part(from, ids_at, &mut draft_ids));
    let mut all = Vec::new();
    for digest in digests {
        all.extend_from_slice(&digest?);
    }
    if head[16..24] != header {
        return Err(format!("{from} is a cache of another file"));
    }
    if head[24..32] != digest_words(&all) {
        return Err(format!("{from} is damaged"));
    }
    let mut source = [0u32; 8];
    source.copy_from_slice(&head[8..16]);
    let floats = float_words.iter().map(|word| f32::from_bits(*word)).collect();
    let rest = Rest { path: from.to_string(), offset: packed_at };
    Ok(Weights { packed, rest, floats, draft_ids, source: hexadecimal(&source) })
}

