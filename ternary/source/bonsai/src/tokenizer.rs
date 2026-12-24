//! Byte pairs as GPT-2 merges them, with the rule by which Qwen 3.5 splits text first.

use crate::gguf::Gguf;
use std::collections::BinaryHeap;

/// Places of byte strings by their hash, with open addressing.
struct Places {
    slots: Vec<u32>,
    mask: usize,
}

const NONE: u32 = u32::MAX;

fn hash_bytes(bytes: &[u8]) -> usize {
    let mut state = 0xcbf2_9ce4_8422_2325u64;
    for byte in bytes {
        state = (state ^ *byte as u64).wrapping_mul(0x0000_0100_0000_01b3);
    }
    (state ^ state >> 29) as usize
}

pub struct Tokenizer {
    /// Each token's bytes as the file spells them, one after another, and where each one ends.
    spelled: Vec<u8>,
    ends: Vec<u32>,
    places: Places,
    /// Pairs of tokens that merge: the pair, its rank and the token that it makes.
    pairs: Vec<(u64, u32, u32)>,
    pair_mask: usize,
    /// Tokens that a text names as they are, such as `<|im_end|>`, and whether they are control tokens.
    specials: Vec<(Vec<u8>, u32, bool)>,
    of_byte: Vec<Vec<u8>>,
    /// The bytes that the characters from 256 on stand for.
    to_byte: Vec<u8>,
    pub end: u32,
    /// The end of a text, which also ends a reply.
    end_of_text: Option<u32>,
}

/// From so many bytes on, a piece's merges go through a heap, since looking at all pairs each time would take too long.
const LONG_PIECE: usize = 48;

/// The character that stands for a byte in the vocabulary.
fn character_of(byte: u32) -> char {
    let is_plain = (33..=126).contains(&byte) || (161..=172).contains(&byte) || (174..=255).contains(&byte);
    if is_plain {
        return char::from_u32(byte).unwrap_or(' ');
    }
    let mut number = 0;
    for other in 0..byte {
        if !((33..=126).contains(&other) || (161..=172).contains(&other) || (174..=255).contains(&other)) {
            number += 1;
        }
    }
    char::from_u32(256 + number).unwrap_or(' ')
}

fn mix(pair: u64) -> usize {
    let state = pair.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    (state ^ state >> 32) as usize
}

#[derive(Clone, Copy, PartialEq)]
enum Class {
    Letter,
    Number,
    Space,
    Line,
    Other,
}

/// The first and the last character of each run of `\p{M}`, from Unicode 17.0.0
const MARKS: [(u32, u32); 327] = [
    (0x300, 0x36f), (0x483, 0x489), (0x591, 0x5bd), (0x5bf, 0x5bf), (0x5c1, 0x5c2), (0x5c4, 0x5c5), (0x5c7, 0x5c7), (0x610, 0x61a),
    (0x64b, 0x65f), (0x670, 0x670), (0x6d6, 0x6dc), (0x6df, 0x6e4), (0x6e7, 0x6e8), (0x6ea, 0x6ed), (0x711, 0x711), (0x730, 0x74a),
    (0x7a6, 0x7b0), (0x7eb, 0x7f3), (0x7fd, 0x7fd), (0x816, 0x819), (0x81b, 0x823), (0x825, 0x827), (0x829, 0x82d), (0x859, 0x85b),
    (0x897, 0x89f), (0x8ca, 0x8e1), (0x8e3, 0x903), (0x93a, 0x93c), (0x93e, 0x94f), (0x951, 0x957), (0x962, 0x963), (0x981, 0x983),
    (0x9bc, 0x9bc), (0x9be, 0x9c4), (0x9c7, 0x9c8), (0x9cb, 0x9cd), (0x9d7, 0x9d7), (0x9e2, 0x9e3), (0x9fe, 0x9fe), (0xa01, 0xa03),
    (0xa3c, 0xa3c), (0xa3e, 0xa42), (0xa47, 0xa48), (0xa4b, 0xa4d), (0xa51, 0xa51), (0xa70, 0xa71), (0xa75, 0xa75), (0xa81, 0xa83),
    (0xabc, 0xabc), (0xabe, 0xac5), (0xac7, 0xac9), (0xacb, 0xacd), (0xae2, 0xae3), (0xafa, 0xaff), (0xb01, 0xb03), (0xb3c, 0xb3c),
    (0xb3e, 0xb44), (0xb47, 0xb48), (0xb4b, 0xb4d), (0xb55, 0xb57), (0xb62, 0xb63), (0xb82, 0xb82), (0xbbe, 0xbc2), (0xbc6, 0xbc8),
    (0xbca, 0xbcd), (0xbd7, 0xbd7), (0xc00, 0xc04), (0xc3c, 0xc3c), (0xc3e, 0xc44), (0xc46, 0xc48), (0xc4a, 0xc4d), (0xc55, 0xc56),
    (0xc62, 0xc63), (0xc81, 0xc83), (0xcbc, 0xcbc), (0xcbe, 0xcc4), (0xcc6, 0xcc8), (0xcca, 0xccd), (0xcd5, 0xcd6), (0xce2, 0xce3),
    (0xcf3, 0xcf3), (0xd00, 0xd03), (0xd3b, 0xd3c), (0xd3e, 0xd44), (0xd46, 0xd48), (0xd4a, 0xd4d), (0xd57, 0xd57), (0xd62, 0xd63),
    (0xd81, 0xd83), (0xdca, 0xdca), (0xdcf, 0xdd4), (0xdd6, 0xdd6), (0xdd8, 0xddf), (0xdf2, 0xdf3), (0xe31, 0xe31), (0xe34, 0xe3a),
    (0xe47, 0xe4e), (0xeb1, 0xeb1), (0xeb4, 0xebc), (0xec8, 0xece), (0xf18, 0xf19), (0xf35, 0xf35), (0xf37, 0xf37), (0xf39, 0xf39),
    (0xf3e, 0xf3f), (0xf71, 0xf84), (0xf86, 0xf87), (0xf8d, 0xf97), (0xf99, 0xfbc), (0xfc6, 0xfc6), (0x102b, 0x103e), (0x1056, 0x1059),
    (0x105e, 0x1060), (0x1062, 0x1064), (0x1067, 0x106d), (0x1071, 0x1074), (0x1082, 0x108d), (0x108f, 0x108f), (0x109a, 0x109d), (0x135d, 0x135f),
    (0x1712, 0x1715), (0x1732, 0x1734), (0x1752, 0x1753), (0x1772, 0x1773), (0x17b4, 0x17d3), (0x17dd, 0x17dd), (0x180b, 0x180d), (0x180f, 0x180f),
    (0x1885, 0x1886), (0x18a9, 0x18a9), (0x1920, 0x192b), (0x1930, 0x193b), (0x1a17, 0x1a1b), (0x1a55, 0x1a5e), (0x1a60, 0x1a7c), (0x1a7f, 0x1a7f),
    (0x1ab0, 0x1add), (0x1ae0, 0x1aeb), (0x1b00, 0x1b04), (0x1b34, 0x1b44), (0x1b6b, 0x1b73), (0x1b80, 0x1b82), (0x1ba1, 0x1bad), (0x1be6, 0x1bf3),
    (0x1c24, 0x1c37), (0x1cd0, 0x1cd2), (0x1cd4, 0x1ce8), (0x1ced, 0x1ced), (0x1cf4, 0x1cf4), (0x1cf7, 0x1cf9), (0x1dc0, 0x1dff), (0x20d0, 0x20f0),
    (0x2cef, 0x2cf1), (0x2d7f, 0x2d7f), (0x2de0, 0x2dff), (0x302a, 0x302f), (0x3099, 0x309a), (0xa66f, 0xa672), (0xa674, 0xa67d), (0xa69e, 0xa69f),
    (0xa6f0, 0xa6f1), (0xa802, 0xa802), (0xa806, 0xa806), (0xa80b, 0xa80b), (0xa823, 0xa827), (0xa82c, 0xa82c), (0xa880, 0xa881), (0xa8b4, 0xa8c5),
    (0xa8e0, 0xa8f1), (0xa8ff, 0xa8ff), (0xa926, 0xa92d), (0xa947, 0xa953), (0xa980, 0xa983), (0xa9b3, 0xa9c0), (0xa9e5, 0xa9e5), (0xaa29, 0xaa36),
    (0xaa43, 0xaa43), (0xaa4c, 0xaa4d), (0xaa7b, 0xaa7d), (0xaab0, 0xaab0), (0xaab2, 0xaab4), (0xaab7, 0xaab8), (0xaabe, 0xaabf), (0xaac1, 0xaac1),
    (0xaaeb, 0xaaef), (0xaaf5, 0xaaf6), (0xabe3, 0xabea), (0xabec, 0xabed), (0xfb1e, 0xfb1e), (0xfe00, 0xfe0f), (0xfe20, 0xfe2f), (0x101fd, 0x101fd),
    (0x102e0, 0x102e0), (0x10376, 0x1037a), (0x10a01, 0x10a03), (0x10a05, 0x10a06), (0x10a0c, 0x10a0f), (0x10a38, 0x10a3a), (0x10a3f, 0x10a3f), (0x10ae5, 0x10ae6),
    (0x10d24, 0x10d27), (0x10d69, 0x10d6d), (0x10eab, 0x10eac), (0x10efa, 0x10eff), (0x10f46, 0x10f50), (0x10f82, 0x10f85), (0x11000, 0x11002), (0x11038, 0x11046),
    (0x11070, 0x11070), (0x11073, 0x11074), (0x1107f, 0x11082), (0x110b0, 0x110ba), (0x110c2, 0x110c2), (0x11100, 0x11102), (0x11127, 0x11134), (0x11145, 0x11146),
    (0x11173, 0x11173), (0x11180, 0x11182), (0x111b3, 0x111c0), (0x111c9, 0x111cc), (0x111ce, 0x111cf), (0x1122c, 0x11237), (0x1123e, 0x1123e), (0x11241, 0x11241),
    (0x112df, 0x112ea), (0x11300, 0x11303), (0x1133b, 0x1133c), (0x1133e, 0x11344), (0x11347, 0x11348), (0x1134b, 0x1134d), (0x11357, 0x11357), (0x11362, 0x11363),
    (0x11366, 0x1136c), (0x11370, 0x11374), (0x113b8, 0x113c0), (0x113c2, 0x113c2), (0x113c5, 0x113c5), (0x113c7, 0x113ca), (0x113cc, 0x113d0), (0x113d2, 0x113d2),
    (0x113e1, 0x113e2), (0x11435, 0x11446), (0x1145e, 0x1145e), (0x114b0, 0x114c3), (0x115af, 0x115b5), (0x115b8, 0x115c0), (0x115dc, 0x115dd), (0x11630, 0x11640),
    (0x116ab, 0x116b7), (0x1171d, 0x1172b), (0x1182c, 0x1183a), (0x11930, 0x11935), (0x11937, 0x11938), (0x1193b, 0x1193e), (0x11940, 0x11940), (0x11942, 0x11943),
    (0x119d1, 0x119d7), (0x119da, 0x119e0), (0x119e4, 0x119e4), (0x11a01, 0x11a0a), (0x11a33, 0x11a39), (0x11a3b, 0x11a3e), (0x11a47, 0x11a47), (0x11a51, 0x11a5b),
    (0x11a8a, 0x11a99), (0x11b60, 0x11b67), (0x11c2f, 0x11c36), (0x11c38, 0x11c3f), (0x11c92, 0x11ca7), (0x11ca9, 0x11cb6), (0x11d31, 0x11d36), (0x11d3a, 0x11d3a),
    (0x11d3c, 0x11d3d), (0x11d3f, 0x11d45), (0x11d47, 0x11d47), (0x11d8a, 0x11d8e), (0x11d90, 0x11d91), (0x11d93, 0x11d97), (0x11ef3, 0x11ef6), (0x11f00, 0x11f01),
    (0x11f03, 0x11f03), (0x11f34, 0x11f3a), (0x11f3e, 0x11f42), (0x11f5a, 0x11f5a), (0x13440, 0x13440), (0x13447, 0x13455), (0x1611e, 0x1612f), (0x16af0, 0x16af4),
    (0x16b30, 0x16b36), (0x16f4f, 0x16f4f), (0x16f51, 0x16f87), (0x16f8f, 0x16f92), (0x16fe4, 0x16fe4), (0x16ff0, 0x16ff1), (0x1bc9d, 0x1bc9e), (0x1cf00, 0x1cf2d),
    (0x1cf30, 0x1cf46), (0x1d165, 0x1d169), (0x1d16d, 0x1d172), (0x1d17b, 0x1d182), (0x1d185, 0x1d18b), (0x1d1aa, 0x1d1ad), (0x1d242, 0x1d244), (0x1da00, 0x1da36),
    (0x1da3b, 0x1da6c), (0x1da75, 0x1da75), (0x1da84, 0x1da84), (0x1da9b, 0x1da9f), (0x1daa1, 0x1daaf), (0x1e000, 0x1e006), (0x1e008, 0x1e018), (0x1e01b, 0x1e021),
    (0x1e023, 0x1e024), (0x1e026, 0x1e02a), (0x1e08f, 0x1e08f), (0x1e130, 0x1e136), (0x1e2ae, 0x1e2ae), (0x1e2ec, 0x1e2ef), (0x1e4ec, 0x1e4ef), (0x1e5ee, 0x1e5ef),
    (0x1e6e3, 0x1e6e3), (0x1e6e6, 0x1e6e6), (0x1e6ee, 0x1e6ef), (0x1e6f5, 0x1e6f5), (0x1e8d0, 0x1e8d6), (0x1e944, 0x1e94a), (0xe0100, 0xe01ef),
];

fn is_mark(code: u32) -> bool {
    let after = MARKS.partition_point(|run| run.0 <= code);
    after > 0 && code <= MARKS[after - 1].1
}

fn class_of(character: char) -> Class {
    let code = character as u32;
    // Letters in circles and squares are alphabetic, but symbols.
    let is_symbol = (0x24b6..=0x24e9).contains(&code) || (0x1f130..=0x1f189).contains(&code);
    if character == '\n' || character == '\r' {
        Class::Line
    } else if character.is_whitespace() {
        Class::Space
    } else if character.is_numeric() {
        Class::Number
    } else if character.is_alphabetic() && !is_symbol || code >= 0x300 && is_mark(code) {
        Class::Letter
    } else {
        Class::Other
    }
}

/// Where the piece that starts at `start` ends:
/// `'s|'t|'re|'ve|'m|'ll|'d` in either case, `[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+`, `\p{N}`,
/// ` ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*`, `\s*[\r\n]+`, `\s+(?!\S)` or `\s+`.
fn end_of_piece(text: &[(char, Class)], start: usize) -> usize {
    let class = |at: usize| text.get(at).map(|found| found.1);
    let lower = |at: usize| text.get(at).map(|found| found.0.to_ascii_lowercase()).unwrap_or(' ');
    let (first, kind) = text[start];
    if first == '\'' {
        let (a, b) = (lower(start + 1), lower(start + 2));
        if a == 's' || a == 't' || a == 'm' || a == 'd' {
            return start + 2;
        }
        if a == 'r' && b == 'e' || a == 'v' && b == 'e' || a == 'l' && b == 'l' {
            return start + 3;
        }
    }
    let mut at = if kind == Class::Letter || kind == Class::Line || kind == Class::Number { start } else { start + 1 };
    if class(at) == Some(Class::Letter) {
        while class(at) == Some(Class::Letter) {
            at += 1;
        }
        return at;
    }
    if kind == Class::Number {
        return start + 1;
    }
    at = if first == ' ' { start + 1 } else { start };
    if class(at) == Some(Class::Other) {
        while class(at) == Some(Class::Other) {
            at += 1;
        }
        while class(at) == Some(Class::Line) {
            at += 1;
        }
        return at;
    }
    // Only white space is left. It goes up to its last line break, or leaves its last character to what follows.
    let mut end = start;
    let mut after_line = start;
    while class(end) == Some(Class::Space) || class(end) == Some(Class::Line) {
        end += 1;
        if text[end - 1].1 == Class::Line {
            after_line = end;
        }
    }
    if after_line > start {
        after_line
    } else if end < text.len() && end - start > 1 {
        end - 1
    } else {
        end
    }
}

impl Tokenizer {
    pub fn new(file: &Gguf) -> Result<Tokenizer, String> {
        let tokens = file.texts("tokenizer.ggml.tokens")?;
        let kinds = file.wholes("tokenizer.ggml.token_type")?;
        let merges = file.texts("tokenizer.ggml.merges")?;
        let end = file.whole("tokenizer.ggml.eos_token_id")? as u32;
        let mut spelled = Vec::new();
        let mut ends = Vec::with_capacity(tokens.len());
        let mut specials = Vec::new();
        let size = (tokens.len() * 2).next_power_of_two();
        let mut places = Places { slots: vec![NONE; size], mask: size - 1 };
        for (token, (from, to)) in tokens.iter().enumerate() {
            let bytes = &file.bytes[*from as usize..*to as usize];
            spelled.extend_from_slice(bytes);
            ends.push(spelled.len() as u32);
            let kind = kinds.get(token).copied().unwrap_or(1);
            if kind == 3 || kind == 4 {
                specials.push((bytes.to_vec(), token as u32, kind == 3));
            }
            let mut slot = hash_bytes(bytes) & places.mask;
            while places.slots[slot] != NONE {
                slot = slot + 1 & places.mask;
            }
            places.slots[slot] = token as u32;
        }
        specials.sort_by_key(|special| usize::MAX - special.0.len());
        let mut of_byte = Vec::new();
        let mut to_byte = Vec::new();
        for byte in 0..256u32 {
            let character = character_of(byte);
            of_byte.push(character.to_string().into_bytes());
            // They have the numbers from 256 on in this order.
            if character as u32 >= 256 {
                to_byte.push(byte as u8);
            }
        }
        let size = (merges.len() * 2).next_power_of_two();
        let mut made = Tokenizer { spelled, ends, places, pairs: vec![(u64::MAX, 0, 0); size], pair_mask: size - 1, specials, of_byte, to_byte, end, end_of_text: None };
        made.end_of_text = made.find(b"<|endoftext|>");
        let mut joined = Vec::new();
        for (rank, (from, to)) in merges.iter().enumerate() {
            let line = &file.bytes[*from as usize..*to as usize];
            let Some(space) = line.iter().skip(1).position(|byte| *byte == b' ') else { continue };
            let (left, right) = (&line[..space + 1], &line[space + 2..]);
            joined.clear();
            joined.extend_from_slice(left);
            joined.extend_from_slice(right);
            let (Some(a), Some(b), Some(c)) = (made.find(left), made.find(right), made.find(&joined)) else { continue };
            let pair = (a as u64) << 32 | b as u64;
            let mut slot = mix(pair) & made.pair_mask;
            while made.pairs[slot].0 != u64::MAX && made.pairs[slot].0 != pair {
                slot = slot + 1 & made.pair_mask;
            }
            if made.pairs[slot].0 == u64::MAX {
                made.pairs[slot] = (pair, rank as u32, c);
            }
        }
        Ok(made)
    }

    pub fn count(&self) -> u32 {
        self.ends.len() as u32
    }

    fn spelling(&self, token: u32) -> &[u8] {
        let at = token as usize;
        if at >= self.ends.len() {
            return &[];
        }
        let start = if at == 0 { 0 } else { self.ends[at - 1] as usize };
        &self.spelled[start..self.ends[at] as usize]
    }

    fn find(&self, bytes: &[u8]) -> Option<u32> {
        let mut slot = hash_bytes(bytes) & self.places.mask;
        loop {
            let token = self.places.slots[slot];
            if token == NONE {
                return None;
            }
            if self.spelling(token) == bytes {
                return Some(token);
            }
            slot = slot + 1 & self.places.mask;
        }
    }

    fn merged(&self, a: u32, b: u32) -> Option<(u32, u32)> {
        let pair = (a as u64) << 32 | b as u64;
        let mut slot = mix(pair) & self.pair_mask;
        loop {
            let found = self.pairs[slot];
            if found.0 == pair {
                return Some((found.1, found.2));
            }
            if found.0 == u64::MAX {
                return None;
            }
            slot = slot + 1 & self.pair_mask;
        }
    }

    fn encode_piece(&self, piece: &str, to: &mut Vec<u32>) {
        let mut tokens = Vec::new();
        for byte in piece.as_bytes() {
            if let Some(token) = self.find(&self.of_byte[*byte as usize]) {
                tokens.push(token);
            }
        }
        if tokens.len() >= LONG_PIECE {
            self.merge_long(&tokens, to);
            return;
        }
        loop {
            let mut best = (NONE, 0usize, 0u32);
            for at in 1..tokens.len() {
                if let Some((rank, token)) = self.merged(tokens[at - 1], tokens[at]) {
                    if rank < best.0 {
                        best = (rank, at, token);
                    }
                }
            }
            if best.0 == NONE {
                break;
            }
            tokens[best.1 - 1] = best.2;
            tokens.remove(best.1);
        }
        to.extend_from_slice(&tokens);
    }

    /// The same merges in the same order: the pair with the least rank first, and of equal ones the leftmost.
    fn merge_long(&self, bytes: &[u32], to: &mut Vec<u32>) {
        let count = bytes.len();
        let mut tokens = bytes.to_vec();
        // The places of the tokens beside each one. `count` stands for none, and a token that has been merged into the one
        // before it is `NONE`.
        let mut next: Vec<usize> = (1..=count).collect();
        let mut previous: Vec<usize> = (0..count).map(|at| if at == 0 { count } else { at - 1 }).collect();
        // The heap gives its largest key first, so the keys are complements of a rank and a place.
        let mut heap: BinaryHeap<u64> = BinaryHeap::new();
        let key = |rank: u32, at: usize| !((rank as u64) << 32 | at as u64);
        for at in 1..count {
            if let Some((rank, _)) = self.merged(tokens[at - 1], tokens[at]) {
                heap.push(key(rank, at - 1));
            }
        }
        while let Some(found) = heap.pop() {
            let (rank, at) = ((!found >> 32) as u32, (!found & 0xffff_ffff) as usize);
            let right = next[at];
            if tokens[at] == NONE || right == count {
                continue;
            }
            // The pair may have changed since.
            let Some((own_rank, token)) = self.merged(tokens[at], tokens[right]) else { continue };
            if own_rank != rank {
                continue;
            }
            tokens[at] = token;
            tokens[right] = NONE;
            next[at] = next[right];
            if next[at] < count {
                previous[next[at]] = at;
                if let Some((rank, _)) = self.merged(token, tokens[next[at]]) {
                    heap.push(key(rank, at));
                }
            }
            if previous[at] < count {
                if let Some((rank, _)) = self.merged(tokens[previous[at]], token) {
                    heap.push(key(rank, previous[at]));
                }
            }
        }
        to.extend(tokens.iter().copied().filter(|token| *token != NONE));
    }

    fn encode_plain(&self, text: &str, to: &mut Vec<u32>) {
        let characters: Vec<(char, Class)> = text.chars().map(|character| (character, class_of(character))).collect();
        let mut start = 0;
        while start < characters.len() {
            let end = end_of_piece(&characters, start);
            let mut piece = String::new();
            for (character, _) in &characters[start..end] {
                piece.push(*character);
            }
            self.encode_piece(&piece, to);
            start = end;
        }
    }

    pub fn encode(&self, text: &str) -> Vec<u32> {
        self.encode_parts(&[(false, text)])
    }

    /// The tokens of some texts one after another. In those that are marked as content, the name of a control token is only text.
    pub fn encode_parts(&self, parts: &[(bool, &str)]) -> Vec<u32> {
        let mut text = String::new();
        let mut ends = Vec::new();
        for (is_content, part) in parts {
            text.push_str(part);
            ends.push((text.len(), *is_content));
        }
        let mut to = Vec::new();
        let bytes = text.as_bytes();
        let (mut start, mut at) = (0, 0);
        for (end, is_content) in ends {
            while at < end {
                let mut found = None;
                if bytes[at] == b'<' {
                    for (special, token, is_control) in &self.specials {
                        if !(is_content && *is_control) && bytes[at..].starts_with(special) {
                            found = Some((special.len(), *token));
                            break;
                        }
                    }
                }
                if let Some((length, token)) = found {
                    self.encode_plain(&text[start..at], &mut to);
                    to.push(token);
                    at += length;
                    start = at;
                } else {
                    at += 1;
                }
            }
        }
        self.encode_plain(&text[start..], &mut to);
        to
    }

    /// Whether a token ends a reply of the server.
    pub fn is_end(&self, token: u32) -> bool {
        token == self.end || Some(token) == self.end_of_text
    }

    /// The bytes that tokens stand for.
    pub fn decode(&self, tokens: &[u32]) -> Vec<u8> {
        let mut to = Vec::new();
        for token in tokens {
            let spelling = self.spelling(*token);
            if self.specials.iter().any(|special| special.1 == *token) {
                to.extend_from_slice(spelling);
                continue;
            }
            let Ok(text) = String::from_utf8(spelling.to_vec()) else { continue };
            for character in text.chars() {
                let code = character as usize;
                to.push(if code < 256 { code as u8 } else { self.to_byte.get(code - 256).copied().unwrap_or(63) });
            }
        }
        to
    }
}
