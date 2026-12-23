//! The forward pass, for one token or a batch of consecutive ones, and the layer that proposes the next tokens.
//!
//! Every thread runs this whole program in step with the others. Each token of a batch has an owner, which keeps its hidden
//! numbers and norms them. The threads share the other work in pieces: some panels of a product, or a head. The result of a
//! piece depends on one token's numbers and on the state before it, in one fixed order of operations. So a token's bits
//! don't depend on the size of its batch, on how many threads there are or on which of them did what.

use crate::cache::{Aligned, Embedding, Weights};
use crate::math::{self, Change, SIDE, Step};
use crate::model::{Floats, Layer, Mixer, Model};
use crate::team::{MOST_PIECES, Team, part};
use proved_ptq1::{BLOCK_WEIGHTS, Choice, INPUT_WORDS, PANEL_ROWS, Tables, add_product, add_prompt_product, are_right_sums, kernel_named, read_digits, read_scales};
use std::cell::RefCell;
use std::ops::Range;
use std::sync::RwLock;
use std::time::Instant;

/// The most tokens in a batch, in a group of them that a product takes at once, and in a batch that keeps what it takes to
/// undo some of its tokens.
pub const MOST_COLUMNS: usize = 96;
pub const GROUP: usize = 24;
pub const MOST_KEPT: usize = 8;

/// The panels of a piece of the logits, which have so many rows.
const LOGIT_PANELS: usize = 16;
/// The tokens of a piece that makes inputs from results, in such a batch.
const LARGE_TOKENS: usize = 4;

/// How many of a token's hidden numbers follow each other in a shard.
const HIDDEN_ROWS: usize = 4 * PANEL_ROWS;

/// The numbers that a linear head takes from its products: a query, a key and a value.
const CHANNELS: usize = 3 * SIDE;

/// Where the final hidden numbers of a token are. Place 0 has those before the last batch, or after `accept` those of the
/// last token that it kept, and the places after it have those of the batch's tokens.
pub const BEFORE: usize = 0;
/// And this place has those that the draft layer gave.
pub const DRAFTED: usize = MOST_COLUMNS + 1;

const PHASE_COUNT: usize = 7;
/// What the time of a thread goes to.
pub const PHASES: [&str; PHASE_COUNT] = ["norms, transforms and inputs", "products of mixers", "linear attention", "full attention", "products of outputs", "products of feeds", "waits"];
const INPUTS: usize = 0;
const MIXERS: usize = 1;
const LINEAR: usize = 2;
const FULL: usize = 3;
const OUTPUTS: usize = 4;
const FEEDS: usize = 5;
const WAITS: usize = 6;

/// What the tokens of a batch did to a head's state: enough to do it again. There is room for `MOST_KEPT` tokens.
struct Changes {
    keys: Vec<f32>,
    keeps: Vec<f32>,
    deltas: Vec<f32>,
}

impl Changes {
    fn new() -> Changes {
        Changes { keys: vec![0.0; MOST_KEPT * SIDE], keeps: vec![0.0; MOST_KEPT], deltas: vec![0.0; MOST_KEPT * SIDE] }
    }

    /// The changes of the first `count` tokens.
    fn first(&self, count: usize) -> Vec<Change<'_>> {
        let mut all = Vec::with_capacity(count);
        for token in 0..count {
            let rows = token * SIDE..(token + 1) * SIDE;
            all.push(Change { key: &self.keys[rows.clone()], keep: self.keeps[token], deltas: &self.deltas[rows] });
        }
        all
    }
}

/// A head of values of a Gated DeltaNet layer.
struct Linear {
    /// The state, without the first `replays` tokens of `past`. The next batch adds those as it goes through the state.
    state: Vec<f32>,
    past: Changes,
    replays: usize,
    /// The changes of the last batch, if it keeps them.
    next: Changes,
    /// The channels of the last three tokens, and then of the batch if it keeps them.
    window: Vec<f32>,
}

/// What the threads of one sequence share: the heads of linear layers, by layer and then by head, and in the same order the
/// keys and then the values of each head with full attention, as pairs of halves. The draft layer is the last of those.
pub struct Memory {
    linears: Vec<RwLock<Linear>>,
    heads: Vec<RwLock<Vec<u32>>>,
    /// The hidden numbers of a batch's tokens: `HIDDEN_ROWS` of them for a group of tokens in each shard, by token. The shards
    /// of the first rows come first, by group. Whoever has a product of such rows adds it right there.
    hidden: Vec<RwLock<Vec<f32>>>,
    /// The logits of the last batch, and those of the draft layer: `LOGIT_PANELS` panels in each piece, which has them by
    /// panel, then by token and then by row, as bits.
    logits: Vec<RwLock<Vec<u32>>>,
    draft_logits: Vec<RwLock<Vec<u32>>>,
}

impl Memory {
    pub fn new(model: &Model) -> Memory {
        let (mut linear, mut full) = (0, usize::from(model.draft.is_some()));
        for layer in &model.layers {
            if let Mixer::Full { .. } = layer.mixer { full += 1 } else { linear += 1 }
        }
        let config = &model.config;
        let new_linear = |_| RwLock::new(Linear { state: vec![0.0; SIDE * SIDE], past: Changes::new(), replays: 0, next: Changes::new(), window: vec![0.0; (3 + MOST_KEPT) * CHANNELS] });
        let logits = |panels: usize| (0..panels.div_ceil(LOGIT_PANELS)).map(|_| RwLock::new(Vec::new())).collect();
        let of_draft = match &model.draft {
            Some(draft) => model.matrices[draft.head].panels,
            None => 0,
        };
        Memory {
            linears: (0..linear * config.linear_heads * config.shares).map(new_linear).collect(),
            heads: (0..full * config.key_value_heads * 2).map(|_| RwLock::new(Vec::new())).collect(),
            hidden: (0..config.width / HIDDEN_ROWS * groups_of(MOST_COLUMNS)).map(|_| RwLock::new(vec![0.0; GROUP * HIDDEN_ROWS])).collect(),
            logits: logits(model.matrices[model.output].panels),
            draft_logits: logits(of_draft),
        }
    }
}

/// How a product goes through a matrix, by the number of tokens.
fn choice_for(columns: usize) -> Choice {
    let narrow = kernel_named("avx512_c1_s2_f1920");
    let (name, run, together) = match columns {
        1 => ("avx512_c1_s2_f1920", 1, 4),
        2 => ("avx512_c2_s2_f1920", 0, 1),
        3 => ("avx512_c3_s1_f1920", 0, 1),
        4 => ("avx512_c4_s1_m_f1920", 0, 1),
        5 => ("avx512_c5_s1_m_f1920", 0, 1),
        6 => ("avx512_c6_s1_m_f1920", 0, 1),
        7 => ("avx512_c7_s1_m_f1920", 0, 1),
        8 => ("avx512_c8_s1_m_f1920", 0, 1),
        // For reading prompts. Each turn has a few records of a panel for all tokens, so that they stay in the first cache.
        _ if columns % 6 == 0 => ("avx512_c6_s1_m_f1920", 4, 1),
        _ => ("avx512_c8_s1_m_f1920", 4, 1),
    };
    Choice { main: kernel_named(name), narrow, run, together }
}

/// The things, of `total` ones, whose numbers a thread keeps. The first one is always thread 0's.
fn owned(total: usize, thread: usize, threads: usize) -> Range<usize> {
    (thread * total).div_ceil(threads)..((thread + 1) * total).div_ceil(threads)
}

/// The groups of a batch, and the tokens of one.
fn groups_of(columns: usize) -> usize {
    columns.div_ceil(GROUP)
}

fn tokens_of(group: usize, columns: usize) -> Range<usize> {
    group * GROUP..((group + 1) * GROUP).min(columns)
}

/// Results that the threads have exchanged: units of `size` rows for each token. A shard has `grain` units for a group of
/// tokens, first by unit, then by token and then by row. The shards of the first units come first, by group.
#[derive(Clone, Copy)]
struct Results {
    set: usize,
    first_shard: usize,
    grain: usize,
    size: usize,
    columns: usize,
}

impl Results {
    /// The shard for some units and a group.
    fn shard(&self, units: usize, group: usize) -> usize {
        self.first_shard + units * groups_of(self.columns) + group
    }
}

/// What a thread needs and never changes.
struct Context<'a> {
    model: &'a Model,
    weights: &'a Weights,
    team: &'a Team,
    memory: &'a Memory,
    tables: Tables,
    choices: Vec<Choice>,
    thread: usize,
    /// Whether to look at the sums that the quantizer writes.
    checks_sums: bool,
    embedding: RefCell<Embedding>,
}

impl Context<'_> {
    fn floats(&self, place: Floats) -> &[f32] {
        &self.weights.floats[place.start..place.start + place.length]
    }

    /// The product of some panels of a matrix and the inputs of `columns` tokens. Batches of 16 and 24 are those that read
    /// prompts, for which the way through the matrix is part of the proved crate.
    fn multiply(&self, matrix: usize, panels: Range<usize>, columns: usize, input: &[u32], to: &mut [u32]) {
        let matrix = &self.model.matrices[matrix];
        let size = matrix.panel_words();
        to.fill(0);
        for plane in 0..matrix.planes {
            let start = matrix.start + plane * matrix.plane_words();
            let packed = &self.weights.packed.all()[start + panels.start * size..start + panels.end * size];
            let is_done = if columns == 16 || columns == 24 {
                add_prompt_product(to, packed, input, &self.tables, panels.len(), columns, matrix.groups)
            } else {
                add_product(to, packed, input, &self.tables, panels.len(), columns, matrix.groups, self.choices[columns])
            };
            if !is_done {
                panic!("a product of {} has wrong lengths", matrix.name);
            }
        }
    }

    /// Writes the inputs of a product for one token, or for some whole blocks of its numbers: signs, the transform and
    /// signed bytes.
    fn prepare(&self, x: &[f32], signs: &[f32], to: &mut [u32], turned: &mut Vec<f32>) {
        turned.resize(x.len(), 0.0);
        math::transform_signed(turned, x, signs, self.model.config.transform);
        math::quantize(to, turned);
        if self.checks_sums && !are_right_sums(to, 1, x.len() / BLOCK_WEIGHTS) {
            panic!("the inputs of a product don't start from their sums");
        }
    }

    /// Shows `length` rows of some tokens from `first` on: each unit's token and row, counted from the first ones, and
    /// its numbers.
    fn gather(&self, results: Results, tokens: Range<usize>, first: usize, length: usize, mut take: impl FnMut(usize, usize, &[u32])) {
        let Results { set, grain, size, columns, .. } = results;
        let units = first / size..(first + length) / size;
        for part in units.start / grain..units.end.div_ceil(grain) {
            for group in tokens.start / GROUP..tokens.end.div_ceil(GROUP) {
                let there = tokens_of(group, columns);
                let own = tokens.start.max(there.start)..tokens.end.min(there.end);
                self.team.read(set, results.shard(part, group), |shard| {
                    for unit in units.start.max(part * grain)..units.end.min((part + 1) * grain) {
                        let from = &shard[(unit - part * grain) * there.len() * size..][..there.len() * size];
                        for (token, from) in own.clone().zip(from[(own.start - there.start) * size..].chunks_exact(size)) {
                            take(token - tokens.start, unit * size - first, from);
                        }
                    }
                });
            }
        }
    }

    /// The same, copied to `to`, which has `length` numbers for each token.
    fn gather_to(&self, results: Results, tokens: Range<usize>, first: usize, length: usize, to: &mut [f32]) {
        self.gather(results, tokens, first, length, |token, row, from| math::copy_bits(&mut to[token * length + row..][..from.len()], from));
    }

    /// Copies the hidden numbers of some tokens, which are all in one group or in several.
    fn read_hidden(&self, tokens: Range<usize>, columns: usize, to: &mut [f32]) {
        let width = self.model.config.width;
        for part in 0..width / HIDDEN_ROWS {
            for group in tokens.start / GROUP..tokens.end.div_ceil(GROUP) {
                let shard = self.memory.hidden[part * groups_of(columns) + group].read().unwrap();
                let there = tokens_of(group, columns);
                for token in tokens.start.max(there.start)..tokens.end.min(there.end) {
                    let from = (token - there.start) * HIDDEN_ROWS;
                    let at = (token - tokens.start) * width + part * HIDDEN_ROWS;
                    to[at..at + HIDDEN_ROWS].copy_from_slice(&shard[from..from + HIDDEN_ROWS]);
                }
            }
        }
    }

    /// Sets the hidden numbers of a token.
    fn write_hidden(&self, token: usize, columns: usize, from: &[f32]) {
        let place = token % GROUP * HIDDEN_ROWS;
        for (part, from) in from.chunks_exact(HIDDEN_ROWS).enumerate() {
            let mut shard = self.memory.hidden[part * groups_of(columns) + token / GROUP].write().unwrap();
            shard[place..place + HIDDEN_ROWS].copy_from_slice(from);
        }
    }

    /// Adds products of some panels and a group's tokens to the hidden numbers, or replaces those.
    fn add_hidden(&self, panels: Range<usize>, group: usize, columns: usize, products: &[u32], replaces: bool) {
        let tokens = tokens_of(group, columns).len();
        let of_shard = HIDDEN_ROWS / PANEL_ROWS;
        for part in panels.start / of_shard..panels.end.div_ceil(of_shard) {
            let mut shard = self.memory.hidden[part * groups_of(columns) + group].write().unwrap();
            for panel in panels.start.max(part * of_shard)..panels.end.min((part + 1) * of_shard) {
                let from = &products[(panel - panels.start) * tokens * PANEL_ROWS..][..tokens * PANEL_ROWS];
                for (hidden, from) in shard.chunks_exact_mut(HIDDEN_ROWS).zip(from.chunks_exact(PANEL_ROWS)) {
                    let to = &mut hidden[panel % of_shard * PANEL_ROWS..][..PANEL_ROWS];
                    if replaces { math::copy_bits(to, from) } else { math::add_bits(to, from) }
                }
            }
        }
    }

    /// The hidden numbers of a token: its row of the embedding with the transform undone.
    fn embed(&self, token: u32, to: &mut [f32]) {
        let model = self.model;
        let matrix = &model.matrices[model.embedding];
        let (panel, row) = (token as usize / PANEL_ROWS, token as usize % PANEL_ROWS);
        assert!(panel < matrix.panels);
        let start = matrix.start + panel * matrix.panel_words();
        let mut read = Vec::new();
        let packed = if start < model.resident_words {
            &self.weights.packed.all()[start..start + matrix.panel_words()]
        } else {
            read.resize(matrix.panel_words(), 0);
            self.embedding.borrow_mut().read(start, &mut read);
            &read[..]
        };
        let mut digits = vec![0u32; to.len()];
        let mut scales = vec![0u32; matrix.groups];
        assert!(read_digits(packed, matrix.groups, row, &mut digits) && read_scales(packed, matrix.groups, row, &mut scales));
        for (index, (to, digit)) in to.iter_mut().zip(&digits).enumerate() {
            let scale = f32::from_bits(scales[index / BLOCK_WEIGHTS]);
            *to = match *digit {
                0 => -scale,
                1 => 0.0,
                _ => scale,
            };
        }
        math::undo_transform(to, self.floats(model.signs_for(to.len())), model.config.transform);
    }
}

/// What a piece of a product multiplies.
#[derive(Clone, Copy, PartialEq)]
enum Rows {
    Short,
    /// Those of two matrices at once
    Double,
    Long,
}

/// The panels of a piece. It takes some 30 microseconds, so that threads don't wait long for the last one.
fn grain_for(columns: usize, rows: Rows) -> usize {
    match rows {
        _ if columns > MOST_KEPT => 1,
        // Four panels take turns.
        Rows::Short if columns == 1 => 8,
        _ if columns == 1 => 4,
        Rows::Short => 4,
        Rows::Double => 2,
        Rows::Long => 1,
    }
}

/// The words of `columns` inputs of `width` numbers.
fn input_words(columns: usize, width: usize) -> usize {
    columns * (width / BLOCK_WEIGHTS) * INPUT_WORDS
}

/// Which tokens of a batch need their logits.
#[derive(Clone, Copy, PartialEq)]
pub enum Wanted {
    Nothing,
    Last,
    All,
}

/// What the draft layer reads at a position: the token there and the final hidden numbers of the one before it.
#[derive(Clone, Copy)]
pub struct DraftRow {
    pub token: u32,
    pub position: usize,
    pub hidden: usize,
}

/// One thread of one sequence.
pub struct Worker<'a> {
    context: Context<'a>,
    set: usize,
    /// How many tokens the state has seen.
    pub position: usize,
    /// The tokens of the last batch that `accept` hasn't been told of, and whether the state before them is still there.
    pending: usize,
    is_kept: bool,
    /// Whether to keep the final hidden numbers of all tokens, which the draft layer needs.
    pub keeps_finals: bool,
    normed: Vec<f32>,
    /// `normed` as short floats, if the model has short rates.
    rounded: Vec<f32>,
    finals: Vec<f32>,
    wide: Vec<f32>,
    turned: Vec<f32>,
    input: Aligned,
    bits: [Vec<u32>; 2],
    /// The position of each token of the batch, and its turns.
    places: Vec<usize>,
    turns: Vec<Vec<(f32, f32)>>,
    logit_columns: usize,
    /// The best logits that this thread has seen for each token, and the pieces of them that it has made.
    found: Vec<(f32, usize)>,
    found_pieces: Vec<usize>,
    /// If there is one, it gets the hidden numbers of each token before the first layer and after each one.
    pub trace: Option<Vec<f32>>,
    /// The time spent on each of `PHASES`, in nanoseconds.
    pub spent: [u64; PHASE_COUNT],
    /// The waits after each of them.
    pub waited: [u64; PHASE_COUNT],
    last_phase: usize,
    last_look: Instant,
}

fn store_bits(to: &mut [u32], from: &[f32]) {
    for (to, from) in to.iter_mut().zip(from) {
        *to = from.to_bits();
    }
}

impl<'a> Worker<'a> {
    pub fn new(model: &'a Model, weights: &'a Weights, team: &'a Team, memory: &'a Memory, thread: usize, checks_sums: bool) -> Worker<'a> {
        let config = &model.config;
        let context = Context { model, weights, team, memory, tables: Tables::new(), choices: (0..=GROUP).map(choice_for).collect(), thread, checks_sums, embedding: RefCell::new(Embedding::new(&weights.rest)) };
        let widest = model.signs.iter().map(|signs| signs.length).max().unwrap_or(0).max(2 * config.width);
        Worker {
            context,
            set: 0,
            position: 0,
            pending: 0,
            is_kept: false,
            keeps_finals: false,
            normed: vec![0.0; MOST_COLUMNS * config.width],
            rounded: if model.has_short_rates { vec![0.0; MOST_COLUMNS * config.width] } else { Vec::new() },
            finals: vec![0.0; (MOST_COLUMNS + 2) * config.width],
            wide: vec![0.0; config.width.max(LARGE_TOKENS * config.transform)],
            turned: Vec::new(),
            input: Aligned::new(input_words(MOST_COLUMNS, widest)),
            bits: [Vec::new(), Vec::new()],
            places: Vec::new(),
            turns: Vec::new(),
            logit_columns: 0,
            found: Vec::new(),
            found_pieces: Vec::new(),
            trace: None,
            spent: [0; PHASE_COUNT],
            waited: [0; PHASE_COUNT],
            last_phase: INPUTS,
            last_look: Instant::now(),
        }
    }

    /// Starts to count times again.
    pub fn forget_times(&mut self) {
        self.spent.fill(0);
        self.waited.fill(0);
    }

    /// Counts the time since the last look as that of a phase.
    fn look(&mut self, phase: usize) {
        let now = Instant::now();
        let spent = (now - self.last_look).as_nanos() as u64;
        self.spent[phase] += spent;
        if phase == WAITS {
            self.waited[self.last_phase] += spent;
        } else {
            self.last_phase = phase;
        }
        self.last_look = now;
    }

    /// Does something with each linear head.
    fn change_linears(&mut self, mut work: impl FnMut(&mut Linear)) {
        let context = &self.context;
        for linear in &context.memory.linears[part(context.memory.linears.len(), context.thread, context.team.threads)] {
            work(&mut linear.write().unwrap());
        }
        context.team.meet();
    }

    /// Forgets all tokens.
    pub fn reset(&mut self) {
        self.change_linears(|linear| {
            linear.state.fill(0.0);
            linear.window.fill(0.0);
            linear.replays = 0;
        });
        self.finals.fill(0.0);
        self.position = 0;
        self.pending = 0;
    }

    /// Meets the others after `fill`, and gives the set with each thread's results.
    fn exchange(&mut self) -> usize {
        self.context.team.meet();
        self.look(WAITS);
        let set = self.set;
        self.set = 1 - set;
        set
    }

    /// Sets the positions of a batch's tokens.
    fn start(&mut self, places: Vec<usize>) {
        let config = &self.context.model.config;
        self.turns.clear();
        for place in &places {
            self.turns.push(math::turns(*place, config.turned, config.turn_base));
        }
        self.places = places;
        self.last_look = Instant::now();
    }

    /// Runs a batch of tokens that follow those accepted. If `keeps`, `accept` may later take fewer than all of them.
    pub fn forward(&mut self, tokens: &[u32], keeps: bool, wanted: Wanted) {
        let columns = tokens.len();
        assert!(columns > 0 && columns <= if keeps { MOST_KEPT } else { MOST_COLUMNS } && self.pending == 0);
        let model = self.context.model;
        let width = model.config.width;
        self.pending = columns;
        self.is_kept = keeps;
        self.start((self.position..self.position + columns).collect());
        for column in owned(columns, self.context.thread, self.context.team.threads) {
            self.context.embed(tokens[column], &mut self.wide[..width]);
            self.context.write_hidden(column, columns, &self.wide[..width]);
        }
        self.context.team.meet();
        self.write_trace(columns);
        let (mut linear, mut full) = (0, 0);
        for layer in &model.layers {
            if let Mixer::Linear { .. } = layer.mixer {
                self.share_normed(columns, layer.norm, true);
                self.mix_linearly(layer, linear, columns);
                linear += 1;
            } else {
                self.share_normed(columns, layer.norm, false);
                self.attend(layer, full, columns, columns);
                full += 1;
            }
            self.feed(layer, columns);
            self.write_trace(columns);
        }
        self.logit_columns = 0;
        if wanted == Wanted::Nothing && !self.keeps_finals {
            return;
        }
        self.share_normed(columns, model.norm, true);
        self.finals[width..(columns + 1) * width].copy_from_slice(&self.normed[..columns * width]);
        assert!(wanted != Wanted::All || columns <= GROUP);
        let first = match wanted {
            Wanted::Nothing => return,
            Wanted::Last => columns - 1,
            Wanted::All => 0,
        };
        self.logit_columns = columns - first;
        self.multiply_logits(model.output, first..columns, false);
        self.context.team.meet();
        self.look(WAITS);
    }

    /// The logits of some tokens whose inputs are there.
    fn multiply_logits(&mut self, matrix: usize, tokens: Range<usize>, is_draft: bool) {
        let context = &self.context;
        let width = context.model.config.width;
        let all = if is_draft { &context.memory.draft_logits } else { &context.memory.logits };
        let input = &self.input.all()[input_words(tokens.start, width)..input_words(tokens.end, width)];
        let (panels, columns) = (context.model.matrices[matrix].panels, tokens.len());
        let (found, found_pieces) = (&mut self.found, &mut self.found_pieces);
        found.clear();
        found.resize(columns, (f32::NEG_INFINITY, usize::MAX));
        found_pieces.clear();
        context.team.share(context.thread, all.len(), |piece| {
            let own = piece * LOGIT_PANELS..((piece + 1) * LOGIT_PANELS).min(panels);
            let mut logits = all[piece].write().unwrap();
            logits.resize(own.len() * columns * PANEL_ROWS, 0);
            context.multiply(matrix, own.clone(), columns, input, &mut logits);
            for (index, bits) in logits.chunks_exact(PANEL_ROWS).enumerate() {
                let found = &mut found[index % columns];
                if math::largest_of_panel(bits) >= found.0 {
                    for (row, bits) in bits.iter().enumerate() {
                        let logit = (f32::from_bits(*bits), (own.start + index / columns) * PANEL_ROWS + row);
                        if is_better(logit, *found) {
                            *found = logit;
                        }
                    }
                }
            }
            found_pieces.push(piece);
        });
        self.look(OUTPUTS);
    }

    /// Keeps the first `count` tokens of the last batch, and undoes the rest: the state is then the one that these tokens
    /// alone would have left, bit for bit, once the next batch or `settle` has done their changes.
    pub fn accept(&mut self, count: usize) {
        assert!(count <= self.pending && (self.is_kept || count == self.pending));
        let is_kept = self.is_kept;
        if is_kept {
            self.change_linears(|linear| {
                linear.window.copy_within(count * CHANNELS..(count + 3) * CHANNELS, 0);
                std::mem::swap(&mut linear.past, &mut linear.next);
                linear.replays = count;
            });
        }
        let width = self.context.model.config.width;
        self.finals.copy_within(count * width..(count + 1) * width, BEFORE * width);
        // Keys and values past the position don't count, and the next batch writes over them.
        self.position += count;
        self.pending = 0;
    }

    /// Does the changes that `accept` has left to the next batch.
    pub fn settle(&mut self) {
        self.change_linears(|linear| {
            math::step_head(&mut linear.state, &linear.past.first(linear.replays), &[], true, &mut [], &mut []);
            linear.replays = 0;
        });
    }

    fn write_trace(&mut self, columns: usize) {
        if let Some(trace) = &mut self.trace {
            if self.context.thread == 0 {
                let hidden = &mut self.wide[..self.context.model.config.width];
                self.context.read_hidden(0..1, columns, hidden);
                trace.extend_from_slice(hidden);
            }
            // Before the others change them
            self.context.team.meet();
        }
    }

    /// Norms the hidden numbers and makes inputs of products of them, for all threads. If `shows`, `normed` gets the normed numbers of all tokens too.
    fn share_normed(&mut self, columns: usize, weight: Floats, shows: bool) {
        let context = &self.context;
        let config = &context.model.config;
        let (width, threads) = (config.width, context.team.threads);
        let row = input_words(1, width);
        let size = row + if shows { width } else { 0 };
        let (normed, turned) = (&mut self.normed, &mut self.turned);
        let own = owned(columns, context.thread, threads);
        context.read_hidden(own.clone(), columns, &mut normed[own.start * width..own.end * width]);
        for column in own {
            let normed = &mut normed[column * width..(column + 1) * width];
            math::root_mean_square_norm(normed, context.floats(weight), config.epsilon);
            context.team.fill(self.set, column, size, |to| {
                let (input, shown) = to.split_at_mut(row);
                context.prepare(normed, context.floats(context.model.signs_for(width)), input, turned);
                store_bits(shown, normed);
            });
        }
        self.look(INPUTS);
        let set = self.exchange();
        let (input, normed) = (self.input.all_mut(), &mut self.normed);
        for column in 0..columns {
            self.context.team.read(set, column, |from| {
                input[column * row..(column + 1) * row].copy_from_slice(&from[..row]);
                if shows {
                    math::copy_bits(&mut normed[column * width..(column + 1) * width], &from[row..]);
                }
            });
        }
    }

    /// Copies the inputs that the threads have made in some pieces of the same size.
    fn take_inputs(&mut self, set: usize, pieces: usize) {
        let input = self.input.all_mut();
        for piece in 0..pieces {
            self.context.team.read(set, piece, |shard| input[piece * shard.len()..(piece + 1) * shard.len()].copy_from_slice(shard));
        }
    }

    /// The product of a matrix and results that the threads have exchanged, added to the hidden numbers.
    fn multiply_output(&mut self, matrix: usize, results: Results, signs: Floats) {
        let context = &self.context;
        let config = &context.model.config;
        // A piece is one of the transform's blocks of a few tokens.
        let (block, columns) = (config.transform, results.columns);
        let blocks = signs.length / block;
        let tokens = if columns > MOST_KEPT { LARGE_TOKENS } else { 1 };
        let words = input_words(1, block);
        let set = self.set;
        let (wide, turned) = (&mut self.wide, &mut self.turned);
        let pieces = columns.div_ceil(tokens) * blocks;
        context.team.share(context.thread, pieces, |piece| {
            let first = piece % blocks * block;
            let own = piece / blocks * tokens..((piece / blocks + 1) * tokens).min(columns);
            context.gather_to(results, own.clone(), first, block, wide);
            let signs = &context.floats(signs)[first..first + block];
            context.team.fill(set, piece, own.len() * words, |to| {
                for (wide, to) in wide.chunks_exact(block).zip(to.chunks_exact_mut(words)) {
                    context.prepare(wide, signs, to, turned);
                }
            });
        });
        self.look(INPUTS);
        self.exchange();
        let input = self.input.all_mut();
        for piece in 0..pieces {
            self.context.team.read(set, piece, |shard| {
                for (token, from) in shard.chunks_exact(words).enumerate() {
                    let at = ((piece / blocks * tokens + token) * blocks + piece % blocks) * words;
                    input[at..at + words].copy_from_slice(from);
                }
            });
        }
        self.multiply_to_hidden(matrix, columns, signs.length, false);
    }

    /// The product of a matrix with `input`, added to the hidden numbers or in their place.
    fn multiply_to_hidden(&mut self, matrix: usize, columns: usize, weights: usize, replaces: bool) {
        let context = &self.context;
        let input = self.input.all();
        let panels = context.model.matrices[matrix].panels;
        let grain = grain_for(columns, if weights > 2 * context.model.config.width { Rows::Long } else { Rows::Short });
        assert!(panels % grain == 0 && panels * PANEL_ROWS == context.model.config.width);
        let parts = panels / grain;
        let products = &mut self.bits[0];
        context.team.share(context.thread, parts * groups_of(columns), |piece| {
            // A thread stays with the inputs of a group.
            let (group, part) = (piece / parts, piece % parts);
            let tokens = tokens_of(group, columns);
            let panels = part * grain..(part + 1) * grain;
            products.resize(grain * tokens.len() * PANEL_ROWS, 0);
            context.multiply(matrix, panels.clone(), tokens.len(), &input[input_words(tokens.start, weights)..input_words(tokens.end, weights)], products);
            context.add_hidden(panels, group, columns, products, replaces);
        });
        self.look(OUTPUTS);
        self.context.team.meet();
        self.look(WAITS);
    }

    /// The products of some matrices with `input`, which has `weights` numbers for each token. Each matrix takes the first
    /// tokens, as many as it says.
    fn multiply_all(&mut self, products: &[(usize, usize)], weights: usize, phase: usize) -> Vec<Results> {
        let context = &self.context;
        // Long rows make long pieces.
        let mut results: Vec<Results> = Vec::with_capacity(products.len());
        let mut pieces = 0;
        for (matrix, columns) in products {
            let panels = context.model.matrices[*matrix].panels;
            let grain = grain_for(*columns, if weights > 2 * context.model.config.width { Rows::Long } else { Rows::Short });
            assert!(panels % grain == 0);
            results.push(Results { set: self.set, first_shard: pieces, grain, size: PANEL_ROWS, columns: *columns });
            pieces += panels / grain * groups_of(*columns);
        }
        assert!(pieces <= MOST_PIECES);
        let input = self.input.all();
        let set = self.set;
        context.team.share(context.thread, pieces, |piece| {
            let mut index = 0;
            while index + 1 < results.len() && results[index + 1].first_shard <= piece {
                index += 1;
            }
            let (matrix, columns) = products[index];
            let grain = results[index].grain;
            // A thread stays with the inputs of a group.
            let parts = context.model.matrices[matrix].panels / grain;
            let (group, part) = ((piece - results[index].first_shard) / parts, (piece - results[index].first_shard) % parts);
            let tokens = tokens_of(group, columns);
            let input = &input[input_words(tokens.start, weights)..input_words(tokens.end, weights)];
            context.team.fill(set, results[index].shard(part, group), grain * tokens.len() * PANEL_ROWS, |shard| context.multiply(matrix, part * grain..(part + 1) * grain, tokens.len(), input, shard));
        });
        self.look(phase);
        self.exchange();
        results
    }

    /// Gated linear units, from the hidden numbers to them.
    fn feed(&mut self, layer: &Layer, columns: usize) {
        self.share_normed(columns, layer.feed_norm, false);
        let context = &self.context;
        let config = &context.model.config;
        let (input, words) = (self.input.all(), input_words(1, config.width));
        let results = Results { set: self.set, first_shard: 0, grain: grain_for(columns, Rows::Double), size: PANEL_ROWS, columns };
        let grain = results.grain;
        let parts = config.feed_width / PANEL_ROWS / grain;
        assert!(parts * groups_of(columns) <= MOST_PIECES);
        let [gate, up] = &mut self.bits;
        context.team.share(context.thread, parts * groups_of(columns), |piece| {
            let (group, part) = (piece / parts, piece % parts);
            let tokens = tokens_of(group, columns);
            let input = &input[tokens.start * words..tokens.end * words];
            let panels = part * grain..(part + 1) * grain;
            let length = grain * tokens.len() * PANEL_ROWS;
            gate.resize(length, 0);
            up.resize(length, 0);
            context.multiply(layer.feed_gate, panels.clone(), tokens.len(), input, gate);
            context.multiply(layer.feed_up, panels, tokens.len(), input, up);
            context.team.fill(results.set, results.shard(part, group), length, |shard| math::silu_times_bits(shard, gate, up));
        });
        self.look(FEEDS);
        self.exchange();
        self.multiply_output(layer.feed_down, results, self.context.model.signs_for(self.context.model.config.feed_width));
    }

    /// A Gated DeltaNet layer. `normed` and `input` have its inputs.
    fn mix_linearly(&mut self, layer: &Layer, index: usize, columns: usize) {
        let Mixer::Linear { joint, gate, out, alpha, beta, convolution, bias, slope, norm } = layer.mixer else { return };
        let width = self.context.model.config.width;
        let is_short = self.context.model.has_short_rates;
        if is_short {
            math::round_short(&mut self.rounded[..columns * width], &self.normed[..columns * width]);
        }
        let results = self.multiply_all(&[(joint, columns), (gate, columns)], width, MIXERS);
        let context = &self.context;
        let config = &context.model.config;
        let (all_keys, shares) = (config.linear_heads, config.shares);
        let heads = all_keys * shares;
        let weights = context.floats(convolution);
        let all = weights.len() / 4;
        let (alpha, beta, bias, slope, norm) = (context.floats(alpha), context.floats(beta), context.floats(bias), context.floats(slope), context.floats(norm));
        let (set, is_kept, normed) = (self.set, self.is_kept, if is_short { &self.rounded } else { &self.normed });
        let dots = if is_short { math::two_dots_short } else { math::two_dots };
        let made = Results { set, first_shard: 0, grain: 1, size: SIDE, columns };
        // The pieces are heads, in the order of the inputs of `out`: those that share a key follow each other.
        context.team.share(context.thread, heads, |piece| {
            let key = piece / shares;
            let head = piece % shares * all_keys + key;
            let mut linear = context.memory.linears[index * heads + head].write().unwrap();
            let Linear { state, past, replays, next, window: own_window } = &mut *linear;
            // Where the head's query, key and value are among the rows of `joint`
            let rows = [key * SIDE, (all_keys + key) * SIDE, (2 * all_keys + head) * SIDE];
            for group in 0..groups_of(columns) {
                let tokens = tokens_of(group, columns);
                let count = tokens.len();
                // A batch that keeps nothing has its channels and changes here, and only its last three tokens' channels stay.
                let mut local_window = [0f32; (3 + GROUP) * CHANNELS];
                let mut local_deltas = [0f32; GROUP * SIDE];
                let window = if is_kept {
                    &mut own_window[..]
                } else {
                    local_window[..3 * CHANNELS].copy_from_slice(&own_window[..3 * CHANNELS]);
                    &mut local_window[..]
                };
                for (kind, first) in rows.iter().enumerate() {
                    context.gather(results[0], tokens.clone(), *first, SIDE, |token, row, from| math::copy_bits(&mut window[(3 + token) * CHANNELS + kind * SIDE + row..][..from.len()], from));
                }
                let mut channels = [0f32; GROUP * CHANNELS];
                for (column, channels) in channels.chunks_exact_mut(CHANNELS).take(count).enumerate() {
                    for (kind, to) in channels.chunks_exact_mut(SIDE).enumerate() {
                        let row = |age: usize| &window[(column + age) * CHANNELS + kind * SIDE..(column + age) * CHANNELS + (kind + 1) * SIDE];
                        let weight = |age: usize| &weights[age * all + rows[kind]..age * all + rows[kind] + SIDE];
                        math::convolve(to, [row(0), row(1), row(2), row(3)], [weight(0), weight(1), weight(2), weight(3)]);
                        math::silu(to);
                        if kind < 2 {
                            math::length_norm(to, config.epsilon);
                        }
                    }
                }
                let mut steps = Vec::with_capacity(count);
                for (column, channels) in channels.chunks_exact(CHANNELS).take(count).enumerate() {
                    let x = &normed[(tokens.start + column) * width..(tokens.start + column + 1) * width];
                    let own = head * width..(head + 1) * width;
                    let [rate, keep] = dots([&beta[own.clone()], &alpha[own]], x);
                    let (rate, keep) = (math::sigmoid(rate), math::decay(keep + bias[head], slope[head]));
                    if is_kept {
                        next.keeps[column] = keep;
                        next.keys[column * SIDE..(column + 1) * SIDE].copy_from_slice(&channels[SIDE..2 * SIDE]);
                    }
                    steps.push(Step { key: &channels[SIDE..2 * SIDE], query: &channels[..SIDE], value: &channels[2 * SIDE..], keep, rate });
                }
                let mut result = [0f32; GROUP * SIDE];
                let deltas = if is_kept { &mut next.deltas[..] } else { &mut local_deltas[..] };
                math::step_head(state, &past.first(*replays), &steps, is_kept, &mut deltas[..count * SIDE], &mut result[..count * SIDE]);
                if !is_kept {
                    *replays = 0;
                    own_window[..3 * CHANNELS].copy_from_slice(&local_window[count * CHANNELS..(count + 3) * CHANNELS]);
                }
                let mut gates = [0f32; GROUP * SIDE];
                context.gather_to(results[1], tokens, head * SIDE, SIDE, &mut gates);
                context.team.fill(set, made.shard(piece, group), count * SIDE, |shard| {
                    for ((to, result), gates) in shard.chunks_exact_mut(SIDE).zip(result.chunks_exact_mut(SIDE)).zip(gates.chunks_exact(SIDE)) {
                        math::root_mean_square_norm(result, norm, config.epsilon);
                        let mut gated = [0f32; SIDE];
                        math::silu_times(&mut gated, gates, result);
                        store_bits(to, &gated);
                    }
                });
            }
        });
        self.look(LINEAR);
        self.exchange();
        self.multiply_output(out, made, self.context.model.signs_for(heads * SIDE));
    }

    /// A layer with full attention, whose first `queries` tokens go on. `input` has its inputs.
    fn attend(&mut self, layer: &Layer, index: usize, columns: usize, queries: usize) {
        let Mixer::Full { query, key, value, out, query_norm, key_norm } = layer.mixer else { return };
        let results = self.multiply_all(&[(query, queries), (key, columns), (value, columns)], self.context.model.config.width, MIXERS);
        let context = &self.context;
        let config = &context.model.config;
        let (size, pairs) = (config.head_width, config.head_width / 2);
        let first = index * config.key_value_heads * 2;
        let (turns, places) = (&self.turns, &self.places);
        let all_heads = config.heads;
        // A piece is the keys or the values of a head.
        context.team.share(context.thread, 2 * config.key_value_heads, |piece| {
            let (head, is_key) = (piece / 2, piece % 2 == 0);
            let mut cache = context.memory.heads[first + piece].write().unwrap();
            let mut numbers = vec![0f32; columns * size];
            context.gather_to(results[if is_key { 1 } else { 2 }], 0..columns, head * size, size, &mut numbers);
            for ((place, turns), numbers) in places.iter().zip(turns).zip(numbers.chunks_exact_mut(size)) {
                if is_key {
                    math::root_mean_square_norm(numbers, context.floats(key_norm), config.epsilon);
                    math::turn(numbers, turns);
                }
                let to = place * pairs..(place + 1) * pairs;
                if cache.len() < to.end {
                    cache.resize(to.end, 0);
                }
                math::pack_halves(&mut cache[to], numbers);
            }
        });
        self.look(FULL);
        // All keys and values are there once the threads meet.
        self.context.team.meet();
        self.look(WAITS);
        if queries == 0 {
            return;
        }
        let context = &self.context;
        let turns = &self.turns;
        let counts: Vec<usize> = self.places[..queries].iter().map(|place| place + 1).collect();
        let made = Results { set: self.set, first_shard: 0, grain: 1, size, columns: queries };
        // A piece is a head for a group of queries.
        context.team.share(context.thread, config.heads * groups_of(queries), |piece| {
            let (head, group) = (piece / groups_of(queries), piece % groups_of(queries));
            let tokens = tokens_of(group, queries);
            let cache = first + head * config.key_value_heads / config.heads * 2;
            let (keys, values) = (context.memory.heads[cache].read().unwrap(), context.memory.heads[cache + 1].read().unwrap());
            // A head's rows are its queries and then its gates.
            let mut all = vec![0f32; tokens.len() * size];
            let mut result = vec![0f32; tokens.len() * size];
            context.gather_to(results[0], tokens.clone(), head * 2 * size, size, &mut all);
            for (query, turns) in all.chunks_exact_mut(size).zip(&turns[tokens.clone()]) {
                math::root_mean_square_norm(query, context.floats(query_norm), config.epsilon);
                math::turn(query, turns);
            }
            math::attend(&mut result, &all, size, &keys, &values, &counts[tokens.clone()]);
            context.gather_to(results[0], tokens, (head * 2 + 1) * size, size, &mut all);
            context.team.fill(made.set, piece, result.len(), |shard| {
                for (x, gate) in result.iter_mut().zip(&all) {
                    *x *= math::sigmoid(*gate);
                }
                store_bits(shard, &result);
            });
        });
        self.look(FULL);
        self.exchange();
        self.multiply_output(out, made, self.context.model.signs_for(all_heads * size));
    }

    /// Multiplies the feed matrices of all layers with inputs of zeros for `columns` tokens, in pieces of `grain` panels, and
    /// gives the seconds that it takes. `run` and `together` are those of `Choice`.
    pub fn time_products(&mut self, columns: usize, name: &str, run: usize, together: usize, grain: usize) -> f64 {
        let choice = Choice { main: kernel_named(name), narrow: kernel_named("avx512_c1_s2_f1920"), run, together };
        let context = &mut self.context;
        let model = context.model;
        let old = std::mem::replace(&mut context.choices[columns], choice);
        let input = &self.input.all()[..input_words(columns, model.config.width)];
        let mut to = vec![0u32; grain * columns * PANEL_ROWS];
        context.team.meet();
        let begin = Instant::now();
        for layer in &model.layers {
            for matrix in [layer.feed_gate, layer.feed_up] {
                context.team.share(context.thread, model.matrices[matrix].panels / grain, |piece| context.multiply(matrix, piece * grain..(piece + 1) * grain, columns, input, &mut to));
                context.team.meet();
            }
        }
        let seconds = begin.elapsed().as_secs_f64();
        self.context.choices[columns] = old;
        seconds
    }

    /// Runs the draft layer on some rows, whose keys and values it keeps. If `predicts`, it gives the token that it expects
    /// after the first row, and how likely it finds it. The row's results are then at `DRAFTED`.
    pub fn draft(&mut self, rows: &[DraftRow], predicts: bool) -> Option<(u32, f32)> {
        let model = self.context.model;
        let draft = model.draft.as_ref()?;
        let columns = rows.len();
        assert!(columns > 0 && columns <= if predicts { GROUP } else { MOST_COLUMNS });
        self.start(rows.iter().map(|row| row.position).collect());
        let context = &self.context;
        let config = &model.config;
        let width = config.width;
        // A piece is one of the two halves of a row.
        let set = self.set;
        let (wide, turned, finals) = (&mut self.wide[..width], &mut self.turned, &self.finals);
        context.team.share(context.thread, 2 * columns, |piece| {
            let row = rows[piece / 2];
            let weight = if piece % 2 == 0 {
                context.embed(row.token, wide);
                draft.token_norm
            } else {
                wide.copy_from_slice(&finals[row.hidden * width..(row.hidden + 1) * width]);
                draft.hidden_norm
            };
            math::root_mean_square_norm(wide, context.floats(weight), config.epsilon);
            let signs = Floats { start: model.signs_for(2 * width).start + piece % 2 * width, length: width };
            context.team.fill(set, piece, input_words(1, width), |to| context.prepare(wide, context.floats(signs), to, turned));
        });
        self.look(INPUTS);
        self.exchange();
        self.take_inputs(set, 2 * columns);
        self.multiply_to_hidden(draft.joint, columns, 2 * width, true);
        self.share_normed(columns, draft.layer.norm, false);
        let index = self.context.memory.heads.len() / (2 * config.key_value_heads) - 1;
        self.attend(&draft.layer, index, columns, usize::from(predicts));
        if !predicts {
            return None;
        }
        self.feed(&draft.layer, 1);
        self.share_normed(1, draft.norm, true);
        self.finals[DRAFTED * width..].copy_from_slice(&self.normed[..width]);
        self.multiply_logits(draft.head, 0..1, true);
        let (logit, row) = self.best_of_team()[0];
        // Whole numbers, so that it doesn't matter which thread has which rows
        let mut sum = 0u64;
        for piece in &self.found_pieces {
            for bits in self.context.memory.draft_logits[*piece].read().unwrap().chunks_exact(PANEL_ROWS) {
                sum += (math::sum_of_powers(bits, logit) as f64 * (1u64 << 32) as f64) as u64;
            }
        }
        let sum = self.sum_over_team(sum as usize);
        Some((self.context.weights.draft_ids[row], ((1u64 << 32) as f64 / sum as f64) as f32))
    }

    /// The best of what the threads have found for each token.
    fn best_of_team(&mut self) -> Vec<(f32, usize)> {
        let found = &self.found;
        self.context.team.fill(self.set, self.context.thread, 2 * found.len(), |shard| {
            for (to, found) in shard.chunks_exact_mut(2).zip(found) {
                to[0] = found.0.to_bits();
                to[1] = found.1.min(u32::MAX as usize) as u32;
            }
        });
        let set = self.exchange();
        let mut best = vec![(f32::NEG_INFINITY, usize::MAX); self.found.len()];
        for thread in 0..self.context.team.threads {
            self.context.team.read(set, thread, |shard| {
                for (best, from) in best.iter_mut().zip(shard.chunks_exact(2)) {
                    let found = (f32::from_bits(from[0]), from[1] as usize);
                    if is_better(found, *best) {
                        *best = found;
                    }
                }
            });
        }
        best
    }

    /// The tokens with the largest logits, and the first one of equal ones, for each token of the last batch that has logits.
    pub fn best(&mut self) -> Vec<u32> {
        self.best_of_team().iter().map(|best| best.1 as u32).collect()
    }

    /// The pieces of the logits that this thread looks at in the methods below, and the first row of them.
    fn own_pieces(&self) -> Range<usize> {
        part(self.context.memory.logits.len(), self.context.thread, self.context.team.threads)
    }

    pub fn first_row(&self) -> usize {
        self.own_pieces().start * LOGIT_PANELS * PANEL_ROWS
    }

    fn logits_of(&self, pieces: Range<usize>, column: usize) -> Vec<u32> {
        let mut own = Vec::new();
        for piece in &self.context.memory.logits[pieces] {
            for bits in piece.read().unwrap().chunks_exact(self.logit_columns.max(1) * PANEL_ROWS) {
                own.extend_from_slice(&bits[column * PANEL_ROWS..(column + 1) * PANEL_ROWS]);
            }
        }
        own
    }

    /// A thread's part of the logits of a token of the last batch, in the order of the vocabulary.
    pub fn own_logits(&self, column: usize) -> Vec<u32> {
        self.logits_of(self.own_pieces(), column)
    }

    /// All logits of a token of the last batch.
    pub fn all_logits(&self, column: usize) -> Vec<u32> {
        self.logits_of(0..self.context.memory.logits.len(), column)
    }

    /// The numbers of a thread's part of the state whose bits differ from another worker's, and how many there are: states,
    /// windows, and the keys and values that count. Both workers have to be settled.
    pub fn compare_state(&self, other: &Worker) -> (usize, usize) {
        let (mut wrong, mut count) = (0, 0);
        let mut compare = |a: u32, b: u32| {
            count += 1;
            if a != b {
                wrong += 1;
            }
        };
        let (thread, threads) = (self.context.thread, self.context.team.threads);
        let (memory, others) = (self.context.memory, other.context.memory);
        for index in part(memory.linears.len(), thread, threads) {
            let (own, others) = (memory.linears[index].read().unwrap(), others.linears[index].read().unwrap());
            assert!(own.replays == 0 && others.replays == 0);
            for (a, b) in own.state.iter().zip(&others.state).chain(own.window[..3 * CHANNELS].iter().zip(&others.window[..3 * CHANNELS])) {
                compare(a.to_bits(), b.to_bits());
            }
        }
        let config = &self.context.model.config;
        let used = self.position * config.head_width / 2;
        let of_model = memory.heads.len() - usize::from(self.context.model.draft.is_some()) * config.key_value_heads * 2;
        for index in part(of_model, thread, threads) {
            let (own, others) = (memory.heads[index].read().unwrap(), others.heads[index].read().unwrap());
            for (a, b) in own[..used].iter().zip(&others[..used]) {
                compare(*a, *b);
            }
        }
        if self.position != other.position {
            wrong += 1;
        }
        (wrong, count)
    }

    pub fn sum_over_team(&mut self, own: usize) -> usize {
        self.context.team.fill(self.set, self.context.thread, 2, |shard| {
            shard[0] = own as u32;
            shard[1] = (own >> 32) as u32;
        });
        let set = self.exchange();
        let mut sum = 0usize;
        for thread in 0..self.context.team.threads {
            self.context.team.read(set, thread, |shard| sum = sum.wrapping_add(shard[0] as usize | (shard[1] as usize) << 32));
        }
        sum
    }
}

/// Whether a logit and its row come before others: a larger one, or an equal one of an earlier row.
fn is_better(a: (f32, usize), b: (f32, usize)) -> bool {
    a.0 > b.0 || a.0 == b.0 && a.1 < b.1
}
