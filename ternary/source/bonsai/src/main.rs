//! Ternary Bonsai 2 on a CPU with AVX-512: `bonsai MODEL.gguf CACHE COMMAND [--threads N] [--predict N] [--batch N]
//! [--depth N] [--least PERCENT] [--keep PERCENT] [--planes N] [--draft-tokens FILE] [--out FILE] [--digest] [--chances]
//! [--profile] [--check-sums]`. Prompts are lines of standard input, where `\n`, `\t` and `\\` stand for one character, or `#tokens` and numbers.
//!
//! - `pack` makes the cache. The other commands make it too if it isn't there. `--draft-tokens` lists the tokens that the
//!   draft layer may propose.
//! - `tokenize` prints the tokens of each prompt.
//! - `generate` continues each prompt greedily. If the model has a draft layer, that proposes up to `--depth` tokens, and one
//!   batch of the model checks them. It goes on as long as it finds all of them right with `--least` percent, and leaves out
//!   a last one below `--keep` percent. The output is the same as with `--depth 0`, which only runs the model.
//! - `serve` answers chat requests over HTTP, see `server`. `--host`, `--port`, `--context`, `--alias` and `--api-key` are its options.
//! - `verify` continues each prompt one token at a time, then runs the same tokens in batches of four, in larger
//!   ones as a prompt is read, and in batches whose last tokens are wrong and undone, and counts the bits that differ in logits and states.
//! - `batches` times the draft layer, batches of one to eight tokens after each prompt, and larger ones.
//! - `products` times the feed matrices' products for each batch size, kernel and way through the matrix.
//! - `logits` writes the logits after each token of each prompt, as floats, to `FILE.0`, `FILE.1` and so on.
//! - `trace` writes the hidden numbers of each token before the first layer and after each one.

mod bits;
mod cache;
mod elementary;
mod engine;
mod gguf;
mod math;
mod model;
mod planes;
mod server;
mod sha256;
mod team;
mod tokenizer;

use engine::{BEFORE, DRAFTED, DraftRow, GROUP, MOST_COLUMNS, MOST_KEPT, Memory, PHASES, Wanted, Worker};
use std::io::{Read, Write};
use std::net::{IpAddr, Ipv4Addr};
use std::time::Instant;
use team::Team;
use tokenizer::Tokenizer;

/// The most tokens that are proposed for a batch. More of them follow as long as all are right with `LEAST` percent, and
/// the last one stays if they are with `KEEP` percent.
const DEPTH: usize = 5;
const LEAST: usize = 60;
const KEEP: usize = 30;

/// The sizes of batches that the kernels for six and eight tokens share without a rest. Smaller ones have their own kernels.
const SIZES: [usize; 8] = [96, 72, 48, 24, 18, 16, 12, 8];

/// How many ternary matrices add up to one of the draft layer.
const PLANES: usize = 3;

struct Options {
    model: String,
    cache: String,
    command: String,
    threads: usize,
    predict: usize,
    batch: usize,
    depth: usize,
    least: usize,
    keep: usize,
    planes: usize,
    draft_tokens: String,
    out: String,
    has_digests: bool,
    has_chances: bool,
    has_profile: bool,
    checks_sums: bool,
    host: IpAddr,
    port: u16,
    /// The most tokens of a prompt and its reply, for the server.
    context: usize,
    alias: String,
    key: String,
}

fn options() -> Result<Options, String> {
    let mut places = Vec::new();
    let mut made = Options {
        model: String::new(),
        cache: String::new(),
        command: String::new(),
        threads: 8,
        predict: 64,
        batch: MOST_COLUMNS,
        depth: DEPTH,
        least: LEAST,
        keep: KEEP,
        planes: PLANES,
        draft_tokens: String::new(),
        out: "out".to_string(),
        has_digests: false,
        has_chances: false,
        has_profile: false,
        checks_sums: false,
        host: IpAddr::V4(Ipv4Addr::LOCALHOST),
        port: 8080,
        context: 4096,
        alias: String::new(),
        key: String::new(),
    };
    let mut words = std::env::args().skip(1);
    while let Some(word) = words.next() {
        if word == "--check-sums" {
            made.checks_sums = true;
        } else if word == "--digest" {
            made.has_digests = true;
        } else if word == "--chances" {
            made.has_chances = true;
        } else if word == "--profile" {
            made.has_profile = true;
        } else if word.starts_with("--") {
            let Some(value) = words.next() else { return Err(format!("{word} needs a value")) };
            if word == "--out" {
                made.out = value;
                continue;
            }
            if word == "--draft-tokens" {
                made.draft_tokens = value;
                continue;
            }
            if word == "--alias" {
                made.alias = value;
                continue;
            }
            if word == "--api-key" {
                if !chat_protocol::is_key(value.as_bytes()) {
                    return Err("--api-key needs 1 to 512 visible ASCII characters".to_string());
                }
                made.key = value;
                continue;
            }
            if word == "--host" {
                let Ok(host) = value.parse::<IpAddr>() else { return Err("--host needs an IP address, such as 127.0.0.1".to_string()) };
                made.host = host;
                continue;
            }
            if word == "--port" {
                let Ok(port) = value.parse::<u16>() else { return Err("--port needs a number up to 65535".to_string()) };
                made.port = port;
                continue;
            }
            let Ok(number) = value.parse::<usize>() else { return Err(format!("{word} needs a number")) };
            match word.as_str() {
                "--threads" => made.threads = number.clamp(1, 64),
                "--predict" => made.predict = number,
                "--batch" => made.batch = number.clamp(1, MOST_COLUMNS),
                "--depth" => made.depth = number.min(MOST_KEPT - 1),
                "--least" => made.least = number,
                "--keep" => made.keep = number,
                "--context" if (16..=32768).contains(&number) => made.context = number,
                "--context" => return Err("--context needs a number from 16 to 32768".to_string()),
                "--planes" => made.planes = number.clamp(1, 3),
                _ => return Err(format!("{word} isn't an option")),
            }
        } else {
            places.push(word);
        }
    }
    if places.len() != 3 {
        return Err("usage: bonsai MODEL.gguf CACHE pack|tokenize|generate|serve|verify|batches|products|logits|trace [--threads N] [--predict N] [--batch N] [--depth N] [--least PERCENT] [--keep PERCENT] [--planes N] [--draft-tokens FILE] [--out FILE] [--digest] [--chances] [--profile] [--check-sums] [--host IP] [--port N] [--context N] [--alias NAME] [--api-key KEY]".to_string());
    }
    made.model = places[0].clone();
    made.cache = places[1].clone();
    made.command = places[2].clone();
    Ok(made)
}

fn unescape(line: &str) -> String {
    let mut text = String::new();
    let mut characters = line.chars();
    while let Some(character) = characters.next() {
        if character != '\\' {
            text.push(character);
            continue;
        }
        match characters.next() {
            Some('n') => text.push('\n'),
            Some('t') => text.push('\t'),
            Some(other) => text.push(other),
            None => text.push('\\'),
        }
    }
    text
}

fn escape(bytes: &[u8]) -> String {
    let mut text = String::new();
    for character in String::from_utf8_lossy(bytes).chars() {
        match character {
            '\n' => text.push_str("\\n"),
            '\t' => text.push_str("\\t"),
            '\\' => text.push_str("\\\\"),
            other => text.push(other),
        }
    }
    text
}

fn read_prompts(tokenizer: &Tokenizer) -> Result<Vec<Vec<u32>>, String> {
    let mut text = String::new();
    if std::io::stdin().read_to_string(&mut text).is_err() {
        return Err("standard input isn't text".to_string());
    }
    let mut prompts = Vec::new();
    for line in text.lines() {
        if line.is_empty() {
            continue;
        }
        let tokens = match line.strip_prefix("#tokens") {
            Some(numbers) => numbers.split_whitespace().filter_map(|number| number.parse::<u32>().ok()).collect(),
            None => tokenizer.encode(&unescape(line)),
        };
        prompts.push(tokens);
    }
    Ok(prompts)
}

fn list(tokens: &[u32]) -> String {
    let words: Vec<String> = tokens.iter().map(|token| token.to_string()).collect();
    words.join(" ")
}

fn write_words(path: &str, words: &[u32]) {
    let mut bytes = Vec::with_capacity(words.len() * 4);
    for word in words {
        bytes.extend_from_slice(&word.to_le_bytes());
    }
    let is_written = match std::fs::File::create(path) {
        Ok(mut file) => file.write_all(&bytes).is_ok(),
        Err(_) => false,
    };
    if !is_written {
        println!("{path} can't be written");
    }
}

/// The parts of a prompt: as many as there are of the largest size in `SIZES` up to `most`, and so on.
fn batches_of(length: usize, most: usize) -> Vec<std::ops::Range<usize>> {
    let mut parts = Vec::new();
    let mut at = 0;
    while at < length {
        let left = (length - at).min(most);
        let size = SIZES.iter().copied().find(|size| *size <= left).unwrap_or(left);
        parts.push(at..at + size);
        at += size;
    }
    parts
}

/// Runs a prompt in batches, and gives the first token after it, or nothing if `goes_on` says no after a batch. If `drafts`,
/// the draft layer reads the prompt too.
fn start(worker: &mut Worker, prompt: &[u32], batch: usize, drafts: bool, mut goes_on: impl FnMut() -> bool) -> Option<u32> {
    worker.reset();
    worker.keeps_finals = drafts;
    let mut token = 0;
    let mut done = 0;
    for part in batches_of(prompt.len(), batch) {
        let tokens = &prompt[part];
        let is_last = done + tokens.len() == prompt.len();
        worker.forward(tokens, false, if is_last { Wanted::Last } else { Wanted::Nothing });
        if is_last {
            token = worker.best()[0];
        }
        if drafts {
            // Each token goes with the hidden numbers of the one before it, which for the batch's first one are at `BEFORE`.
            let rows: Vec<DraftRow> = tokens.iter().enumerate().map(|(index, token)| DraftRow { token: *token, position: done + index, hidden: BEFORE + index }).collect();
            worker.draft(&rows, false);
        }
        worker.accept(tokens.len());
        done += tokens.len();
        if !is_last && !goes_on() {
            return None;
        }
    }
    Some(token)
}

/// How a prompt was continued.
#[derive(Default)]
struct Counts {
    batches: usize,
    drafts: usize,
    drafted: usize,
    accepted: usize,
    digest: usize,
    /// How likely the draft layer found each token that it proposed, and after those of a batch how many were right.
    chances: Vec<f32>,
}

/// Continues a prompt after its first new token, with batches of the last token and those that the draft layer proposes.
/// A proposed token stays if it is the model's own choice after the tokens before it, and the model's choice after the last
/// one that stays is the next token. `take` gets the new tokens after each batch, and says whether to go on.
fn continue_prompt(worker: &mut Worker, first: u32, depth: usize, options: &Options, predict: usize, end: u32, mut take: impl FnMut(&[u32]) -> bool) -> (Vec<u32>, Counts) {
    let (least, keep) = (options.least as f32 / 100.0, options.keep as f32 / 100.0);
    let mut counts = Counts::default();
    let mut token = first;
    let mut made = Vec::new();
    let mut taken = 0;
    // Tokens that the model has taken and the draft layer hasn't read yet
    let mut unread: Vec<DraftRow> = Vec::new();
    loop {
        made.push(token);
        let goes_on = take(&made[taken..]);
        taken = made.len();
        if !goes_on || token == end || made.len() >= predict {
            return (made, counts);
        }
        let position = worker.position;
        let most = depth.min(predict - made.len() - 1);
        let mut batch = vec![token];
        let mut rows = vec![DraftRow { token, position, hidden: BEFORE }];
        rows.append(&mut unread);
        let mut chance = 1.0;
        while batch.len() <= most {
            let Some((token, own_chance)) = worker.draft(&rows, true) else { break };
            counts.drafts += 1;
            chance *= own_chance;
            if chance < keep {
                break;
            }
            rows = vec![DraftRow { token, position: position + batch.len(), hidden: DRAFTED }];
            batch.push(token);
            counts.chances.push(own_chance);
            if chance < least {
                break;
            }
        }
        worker.forward(&batch, batch.len() > 1, Wanted::All);
        let best = worker.best();
        let mut right = 0;
        while right + 1 < batch.len() && batch[right + 1] == best[right] {
            right += 1;
        }
        if options.has_digests {
            // Plain decoding doesn't run the end token, so what follows one here doesn't count.
            for column in (0..=right).take_while(|column| batch[*column] != end) {
                counts.digest = counts.digest.wrapping_add(digest(position + column, worker.first_row(), &worker.own_logits(column)));
            }
        }
        worker.accept(right + 1);
        counts.batches += 1;
        counts.drafted += batch.len() - 1;
        counts.accepted += right;
        counts.chances.push(-(right as f32));
        for index in 1..=right {
            made.push(batch[index]);
            if batch[index] == end {
                take(&made[taken..]);
                return (made, counts);
            }
            unread.push(DraftRow { token: batch[index], position: position + index, hidden: index });
        }
        token = best[right];
    }
}

fn generate(worker: &mut Worker, index: usize, prompt: &[u32], options: &Options, tokenizer: &Tokenizer, depth: usize, prints: bool) {
    worker.forget_times();
    let begin = Instant::now();
    let Some(token) = start(worker, prompt, options.batch, depth > 0, || true) else { return };
    let of_prompt = begin.elapsed().as_secs_f64();
    if options.has_profile && prints {
        println!("profile of the prompt, for each token");
        print_profile(worker, prompt.len());
    }
    worker.forget_times();
    let begin = Instant::now();
    let (tokens, counts) = continue_prompt(worker, token, depth, options, options.predict, tokenizer.end, |_| true);
    let of_steps = begin.elapsed().as_secs_f64();
    let digest = if options.has_digests { worker.sum_over_team(counts.digest) } else { 0 };
    if prints {
        println!("prompt {index} tokens {}", list(prompt));
        println!("output {index} tokens {}", list(&tokens));
        println!("text {index} {}", escape(&tokenizer.decode(&tokens)));
        let steps = tokens.len() - 1;
        println!("speed {index} prompt {} tokens {:.2} per s decode {steps} tokens {:.2} per s", prompt.len(), prompt.len() as f64 / of_prompt, steps as f64 / of_steps);
        println!("drafts {index} batches {} runs of the draft layer {} proposed {} accepted {}", counts.batches, counts.drafts, counts.drafted, counts.accepted);
        if options.has_digests {
            println!("digest {index} {digest:016x}");
        }
        if options.has_chances {
            println!("chances {index} {:?}", counts.chances);
        }
        if options.has_profile {
            print_profile(worker, counts.batches);
        }
    }
}

/// The time of the first thread for each batch.
fn print_profile(worker: &Worker, batches: usize) {
    for (name, spent) in PHASES.iter().zip(&worker.spent) {
        println!("profile {name}: {:.3} ms", *spent as f64 / 1e6 / batches.max(1) as f64);
    }
    for (name, waited) in PHASES.iter().zip(&worker.waited).filter(|(_, waited)| **waited > 0) {
        println!("profile waits after {name}: {:.3} ms", *waited as f64 / 1e6 / batches.max(1) as f64);
    }
}

/// Times batches of each size after a prompt. Nothing of them stays, so all have the same state before them.
fn time_batches(worker: &mut Worker, prompt: &[u32], options: &Options, prints: bool) {
    let drafts = options.depth > 0;
    start(worker, prompt, options.batch, drafts, || true);
    if drafts {
        let mut times = Vec::new();
        worker.forget_times();
        for index in 0..options.predict {
            let begin = Instant::now();
            worker.draft(&[DraftRow { token: prompt[index % prompt.len()], position: prompt.len(), hidden: BEFORE }], true);
            times.push(begin.elapsed().as_secs_f64() * 1000.0);
        }
        times.sort_by(|a, b| a.total_cmp(b));
        if prints {
            println!("batch of draft layer: median {:.2} ms, least {:.2} ms", times[times.len() / 2], times[0]);
            if options.has_profile {
                print_profile(worker, times.len());
            }
        }
    }
    let mut of_one = 0.0;
    for columns in (1..=MOST_KEPT).chain([12, 16, 18, 24, 48, 96]) {
        let mut tokens = prompt.to_vec();
        while tokens.len() < columns {
            tokens.extend_from_slice(prompt);
        }
        let tokens = &tokens[..columns];
        let is_large = columns > MOST_KEPT;
        let mut times = Vec::new();
        worker.forget_times();
        for _ in 0..options.predict {
            let begin = Instant::now();
            // Larger batches read prompts, so they have no logits and stay.
            worker.forward(tokens, !is_large, if is_large { Wanted::Nothing } else { Wanted::All });
            if !is_large {
                worker.best();
            }
            times.push(begin.elapsed().as_secs_f64() * 1000.0);
            worker.accept(if is_large { columns } else { 0 });
        }
        times.sort_by(|a, b| a.total_cmp(b));
        let median = times[times.len() / 2];
        if columns == 1 {
            of_one = median;
        }
        if prints {
            println!("batch of {} tokens: median {median:.2} ms, least {:.2} ms, {:.3} times a batch of one", tokens.len(), times[0], median / of_one);
            if options.has_profile {
                print_profile(worker, times.len());
            }
        }
    }
}

/// Times products for each batch size, kernel and way through a matrix, in all threads at once.
fn time_products(worker: &mut Worker, options: &Options, prints: bool) {
    for (columns, kernels) in [(8, &[8, 4][..]), (24, &[8, 6, 4])] {
        for kernel in kernels {
            let name = format!("avx512_c{kernel}_s1_m_f1920");
            for (run, together, grain) in [(0, 1, 4), (0, 1, 2), (2, 1, 2), (4, 1, 2), (8, 1, 2), (4, 1, 1), (8, 4, 4)] {
                let mut times = Vec::new();
                for _ in 0..options.predict {
                    times.push(worker.time_products(columns, &name, run, together, grain) * 1000.0 / columns as f64);
                }
                times.sort_by(|a, b| a.total_cmp(b));
                if prints {
                    println!("products {columns} tokens, kernel {kernel}, run {run}, together {together}, pieces of {grain}: median {:.3} ms for each token, least {:.3}", times[times.len() / 2], times[0]);
                }
            }
        }
    }
}

/// A number for logits that doesn't depend on which thread has which rows.
fn digest(position: usize, first: usize, logits: &[u32]) -> usize {
    let mut sum = 0usize;
    for (row, bits) in logits.iter().enumerate() {
        let state = ((position * 1_000_003 + first + row) as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ *bits as u64;
        let state = (state ^ state >> 31).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        sum = sum.wrapping_add((state ^ state >> 29) as usize);
    }
    sum
}

/// How many of each batch of four are right in the test that undoes the others.
const KEPT: [usize; 7] = [1, 3, 0, 2, 4, 1, 2];

fn verify(workers: &mut [Worker; 3], index: usize, prompt: &[u32], options: &Options, tokenizer: &Tokenizer, prints: bool) -> usize {
    let [single, batched, undone] = workers;
    let mut tokens = prompt.to_vec();
    let mut logits: Vec<Vec<u32>> = Vec::new();
    let mut sum = 0usize;
    single.reset();
    let mut at = 0;
    while at < tokens.len() {
        single.forward(&tokens[at..at + 1], false, Wanted::All);
        let own = single.own_logits(0);
        sum = sum.wrapping_add(digest(at, single.first_row(), &own));
        logits.push(own);
        at += 1;
        if at == tokens.len() && tokens.len() < prompt.len() + options.predict {
            let token = single.best()[0];
            tokens.push(token);
        }
        single.accept(1);
    }
    let differences = |worker: &Worker, column: usize, position: usize| {
        let mut wrong = 0;
        for (a, b) in worker.own_logits(column).iter().zip(&logits[position]) {
            if a != b {
                wrong += 1;
            }
        }
        wrong
    };
    let (mut of_batches, mut of_large, mut of_undone) = (0, 0, 0);
    let (mut batches, mut rollbacks, mut compared) = (0, 0, 0);
    batched.reset();
    for (number, part) in tokens.chunks(4).enumerate() {
        batched.forward(part, number % 2 == 0, Wanted::All);
        for column in 0..part.len() {
            of_batches += differences(batched, column, number * 4 + column);
        }
        batched.accept(part.len());
        batches += 1;
    }
    single.settle();
    batched.settle();
    let (batched_state, count) = batched.compare_state(single);
    // As prompts are read. More tokens than a group's only have logits for the last one.
    batched.reset();
    let (mut at, mut sizes) = (0, Vec::new());
    while at < tokens.len() {
        let size = [24, 16, 96, 13, 7, 60][sizes.len() % 6].min(tokens.len() - at);
        let with_logits = if size > GROUP { 1 } else { size };
        batched.forward(&tokens[at..at + size], false, if size > GROUP { Wanted::Last } else { Wanted::All });
        for column in 0..with_logits {
            of_large += differences(batched, column, at + size - with_logits + column);
        }
        batched.accept(size);
        at += size;
        sizes.push(size);
    }
    batched.settle();
    let (large_state, _) = batched.compare_state(single);
    undone.reset();
    let mut at = 0;
    while at < tokens.len() {
        let kept = KEPT[rollbacks % KEPT.len()].min(tokens.len() - at);
        let mut part = tokens[at..at + kept].to_vec();
        while part.len() < 4 {
            // Another token than the right one
            let right = tokens.get(at + part.len()).copied().unwrap_or(0);
            part.push((right + 7919) % tokenizer.count());
        }
        undone.forward(&part, true, Wanted::All);
        for column in 0..kept {
            of_undone += differences(undone, column, at + column);
            compared += 1;
        }
        undone.accept(kept);
        at += kept;
        rollbacks += 1;
    }
    undone.settle();
    let (undone_state, _) = undone.compare_state(single);
    let mut totals = Vec::new();
    for own in [of_batches, batched_state, of_undone, undone_state, count, sum, of_large, large_state] {
        totals.push(single.sum_over_team(own));
    }
    if prints {
        println!("verify {index} prompt {} all {} text {}", prompt.len(), tokens.len(), escape(&tokenizer.decode(&tokens[prompt.len()..])));
        println!("verify {index} batches of 4: {batches}, logits that differ {}, numbers of the state that differ {} of {}", totals[0], totals[1], totals[4]);
        println!("verify {index} batches of {}: logits that differ {}, numbers of the state that differ {} of {}", sizes.iter().map(|size| size.to_string()).collect::<Vec<String>>().join(" "), totals[6], totals[7], totals[4]);
        println!("verify {index} batches with undone tokens: {rollbacks}, tokens compared {compared}, logits that differ {}, numbers of the state that differ {} of {}", totals[2], totals[3], totals[4]);
        println!("digest {index} {:016x}", totals[5]);
    }
    totals[0] + totals[1] + totals[2] + totals[3] + totals[6] + totals[7]
}

fn run(begin: Instant) -> Result<(), String> {
    let options = options()?;
    let file = gguf::Gguf::open(&options.model)?;
    let model = model::Model::new(&file, options.planes)?;
    let (weights, tokenizer) = std::thread::scope(|scope| {
        let tokenizer = scope.spawn(|| Tokenizer::new(&file));
        let is_there = std::fs::metadata(&options.cache).is_ok() && options.command != "pack";
        let made = if is_there { Ok(()) } else { cache::make(&options.model, &options.cache, &options.draft_tokens, &file, &model, options.threads) };
        let weights = made.and_then(|()| cache::load(&options.cache, &file, &model, options.threads));
        (weights, tokenizer.join().unwrap())
    });
    let (weights, tokenizer) = (weights?, tokenizer?);
    println!("ready {:.3} s, {} packed words, weights of the file {}", begin.elapsed().as_secs_f64(), model.words, weights.source);
    if options.command == "pack" {
        return Ok(());
    }
    if options.command == "serve" {
        return server::serve(&options, &file, &model, &weights, &tokenizer);
    }
    let prompts = read_prompts(&tokenizer)?;
    if options.command == "tokenize" {
        for prompt in &prompts {
            println!("tokens {}", list(prompt));
        }
        return Ok(());
    }
    if !["generate", "verify", "batches", "products", "logits", "trace"].contains(&options.command.as_str()) {
        return Err(format!("{} isn't a command", options.command));
    }
    let team = Team::new(options.threads);
    let memories = [Memory::new(&model), Memory::new(&model), Memory::new(&model)];
    std::thread::scope(|scope| {
        for thread in 0..options.threads {
            let (options, model, weights, tokenizer, prompts, team, memories) = (&options, &model, &weights, &tokenizer, &prompts, &team, &memories);
            scope.spawn(move || {
                let is_first = thread == 0;
                let new = |memory: usize| Worker::new(model, weights, team, &memories[memory], thread, options.checks_sums);
                if options.command == "verify" {
                    let mut workers = [new(0), new(1), new(2)];
                    let mut wrong = 0;
                    for (index, prompt) in prompts.iter().enumerate() {
                        wrong += verify(&mut workers, index, prompt, options, tokenizer, is_first);
                    }
                    if is_first {
                        println!("verified {} prompts with {} threads, differences {wrong}", prompts.len(), team.threads);
                    }
                    return;
                }
                let mut worker = new(0);
                for (index, prompt) in prompts.iter().enumerate() {
                    if options.command == "generate" {
                        let depth = if model.draft.is_some() { options.depth } else { 0 };
                        generate(&mut worker, index, prompt, options, tokenizer, depth, is_first);
                        continue;
                    }
                    if options.command == "batches" {
                        time_batches(&mut worker, prompt, options, is_first);
                        continue;
                    }
                    if options.command == "products" {
                        time_products(&mut worker, options, is_first);
                        continue;
                    }
                    worker.reset();
                    let is_trace = options.command == "trace";
                    if is_trace {
                        worker.trace = Some(Vec::new());
                    }
                    let mut all = Vec::new();
                    for token in prompt {
                        worker.forward(&[*token], false, Wanted::All);
                        if !is_trace {
                            let logits = worker.all_logits(0);
                            if is_first {
                                all.extend_from_slice(&logits);
                            }
                        }
                        worker.accept(1);
                    }
                    if is_first {
                        if let Some(trace) = &worker.trace {
                            all = trace.iter().map(|x| x.to_bits()).collect();
                        }
                        write_words(&format!("{}.{index}", options.out), &all);
                    }
                }
            });
        }
    });
    Ok(())
}

fn main() {
    let begin = Instant::now();
    if let Err(problem) = run(begin) {
        println!("error: {problem}");
        std::process::exit(1);
    }
}
