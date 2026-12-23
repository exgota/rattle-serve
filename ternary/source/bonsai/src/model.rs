//! What a `qwen35` file says of its model, and where the packed weights of each matrix are.

use crate::gguf::{Gguf, TYPE_BF16, TYPE_F32, TYPE_PTQ1};
use crate::math::SIDE;
use crate::planes;
use crate::sha256::PARTS_WORDS;
use proved_ptq1::{BLOCK_WEIGHTS, PANEL_ROWS, RECORD_WORDS};

/// How many tokens the head of the draft layer knows, if the vocabulary has as many.
const DRAFT_TOKENS: usize = 1 << 16;

/// What the file has for a matrix.
#[derive(Clone, Copy, PartialEq)]
pub enum Source {
    /// PTQ1_0 blocks, for every row.
    Ternary,
    /// PTQ1_0 blocks, of which this matrix has the rows of the draft tokens.
    TernaryRows,
    /// Blocks of a type that `planes` reads and makes ternary.
    Dense(u32),
}

/// A sum of ternary matrices of the same shape, and mostly of only one.
#[derive(Clone)]
pub struct Matrix {
    pub name: String,
    pub source: Source,
    pub planes: usize,
    pub panels: usize,
    pub groups: usize,
    /// Its first word among all the packed weights.
    pub start: usize,
    /// Where its blocks are in the GGUF file.
    pub offset: u64,
}

impl Matrix {
    pub fn panel_words(&self) -> usize {
        self.groups * RECORD_WORDS
    }

    pub fn plane_words(&self) -> usize {
        self.panels * self.panel_words()
    }
}

/// Which floats of `Model::floats` a tensor has.
#[derive(Clone, Copy)]
pub struct Floats {
    pub start: usize,
    pub length: usize,
}

pub enum Mixer {
    /// A Gated DeltaNet layer. `joint` has the rows of all queries, then of all keys and then of all values.
    Linear { joint: usize, gate: usize, out: usize, alpha: Floats, beta: Floats, convolution: Floats, bias: Floats, slope: Floats, norm: Floats },
    /// A layer with full attention.
    Full { query: usize, key: usize, value: usize, out: usize, query_norm: Floats, key_norm: Floats },
}

/// One block of the model. Its fields are places in `Model::matrices` and `Model::floats`.
pub struct Layer {
    pub norm: Floats,
    pub mixer: Mixer,
    pub feed_norm: Floats,
    pub feed_gate: usize,
    pub feed_up: usize,
    pub feed_down: usize,
}

/// The layer that proposes the next tokens. Its inputs are a token and the hidden numbers before it.
pub struct Draft {
    pub token_norm: Floats,
    pub hidden_norm: Floats,
    pub joint: usize,
    pub layer: Layer,
    pub norm: Floats,
    /// The rows of the output matrix for the draft tokens.
    pub head: usize,
}

pub struct Config {
    pub layers: usize,
    pub width: usize,
    pub feed_width: usize,
    pub vocabulary: usize,
    pub epsilon: f32,
    /// The block of the Hadamard transforms.
    pub transform: usize,
    /// Heads of queries and keys of the linear layers, and how many heads of values share each of them. Those have a state
    /// of `math::SIDE` times `math::SIDE` each.
    pub linear_heads: usize,
    pub shares: usize,
    pub heads: usize,
    pub key_value_heads: usize,
    pub head_width: usize,
    pub turned: usize,
    pub turn_base: f32,
}

/// A tensor of floats in the file. `is_short` if it has only their upper halves.
pub struct Tensor {
    pub name: String,
    pub offset: u64,
    pub length: usize,
    pub is_short: bool,
}

/// Where everything is. The numbers themselves are in `Weights`.
pub struct Model {
    pub config: Config,
    pub layers: Vec<Layer>,
    pub draft: Option<Draft>,
    pub draft_tokens: usize,
    pub embedding: usize,
    pub output: usize,
    pub norm: Floats,
    /// The signs for inputs of each width that the file has some for.
    pub signs: Vec<Floats>,
    pub matrices: Vec<Matrix>,
    pub words: usize,
    /// How many of the packed words stay in memory. The rest are those of the embedding, of which a token needs one panel.
    pub resident_words: usize,
    /// Whether the weights of the linear layers' rates are short, so that their inputs are rounded to short floats too.
    pub has_short_rates: bool,
    pub tensors: Vec<Tensor>,
    pub floats: usize,
}

struct Layout<'a> {
    file: &'a Gguf,
    planes: usize,
    matrices: Vec<Matrix>,
    words: usize,
    tensors: Vec<Tensor>,
    floats: usize,
}

impl Layout<'_> {
    fn matrix(&mut self, name: &str, weights: usize, rows: usize) -> Result<usize, String> {
        self.matrix_from(name, weights, rows, rows, Source::Ternary)
    }

    /// A matrix of `rows` rows from a tensor of `all` rows.
    fn matrix_from(&mut self, name: &str, weights: usize, all: usize, rows: usize, source: Source) -> Result<usize, String> {
        let tensor = self.file.tensor(name)?;
        let is_dense = matches!(source, Source::Dense(_));
        let (source, planes) = if is_dense { (Source::Dense(tensor.kind), self.planes) } else { (source, 1) };
        let is_kind = if is_dense { planes::row_bytes(tensor.kind, weights) > 0 } else { tensor.kind == TYPE_PTQ1 };
        if !is_kind || tensor.dimensions != [weights, all] || rows % PANEL_ROWS != 0 || weights % BLOCK_WEIGHTS != 0 {
            return Err(format!("{name} isn't a matrix of {all} rows and {weights} weights of the wanted type"));
        }
        let (panels, groups) = (rows / PANEL_ROWS, weights / BLOCK_WEIGHTS);
        self.matrices.push(Matrix { name: name.to_string(), source, planes, panels, groups, start: self.words, offset: tensor.offset });
        self.words += planes * panels * groups * RECORD_WORDS;
        Ok(self.matrices.len() - 1)
    }

    /// The parts of a block that all kinds of layers have, and those of full attention.
    fn block(&mut self, name: &dyn Fn(&str) -> String, mixer: Mixer, config: &Config, source: Source) -> Result<Layer, String> {
        let (width, feed) = (config.width, config.feed_width);
        Ok(Layer {
            norm: self.floats(&name("attn_norm.weight"), width)?,
            mixer,
            feed_norm: self.floats(&name("post_attention_norm.weight"), width)?,
            feed_gate: self.matrix_from(&name("ffn_gate.weight"), width, feed, feed, source)?,
            feed_up: self.matrix_from(&name("ffn_up.weight"), width, feed, feed, source)?,
            feed_down: self.matrix_from(&name("ffn_down.weight"), feed, width, width, source)?,
        })
    }

    fn full(&mut self, name: &dyn Fn(&str) -> String, config: &Config, source: Source) -> Result<Mixer, String> {
        let (width, all, some) = (config.width, config.heads * config.head_width, config.key_value_heads * config.head_width);
        Ok(Mixer::Full {
            query: self.matrix_from(&name("attn_q.weight"), width, 2 * all, 2 * all, source)?,
            key: self.matrix_from(&name("attn_k.weight"), width, some, some, source)?,
            value: self.matrix_from(&name("attn_v.weight"), width, some, some, source)?,
            out: self.matrix_from(&name("attn_output.weight"), all, width, width, source)?,
            query_norm: self.floats(&name("attn_q_norm.weight"), config.head_width)?,
            key_norm: self.floats(&name("attn_k_norm.weight"), config.head_width)?,
        })
    }

    fn floats(&mut self, name: &str, length: usize) -> Result<Floats, String> {
        let tensor = self.file.tensor(name)?;
        let count: usize = tensor.dimensions.iter().product();
        if tensor.kind != TYPE_F32 && tensor.kind != TYPE_BF16 || count != length {
            return Err(format!("{name} doesn't have {length} floats"));
        }
        self.tensors.push(Tensor { name: name.to_string(), offset: tensor.offset, length, is_short: tensor.kind == TYPE_BF16 });
        let start = self.floats;
        self.floats += length;
        Ok(Floats { start, length })
    }
}

impl Model {
    /// What a file has. `planes` ternary matrices add up to one of the draft layer.
    pub fn new(file: &Gguf, planes: usize) -> Result<Model, String> {
        if file.text("general.architecture")? != b"qwen35" {
            return Err("the model isn't a qwen35 one".to_string());
        }
        // Blocks that only draft tokens come after the others, and `block_count` counts them.
        let draft_layers = file.whole("qwen35.nextn_predict_layers").unwrap_or(0);
        let linear_heads = file.whole("qwen35.ssm.group_count")?.max(1);
        let state_heads = file.whole("qwen35.ssm.time_step_rank")?;
        let config = Config {
            layers: file.whole("qwen35.block_count")? - draft_layers,
            width: file.whole("qwen35.embedding_length")?,
            feed_width: file.whole("qwen35.feed_forward_length")?,
            vocabulary: file.texts("tokenizer.ggml.tokens")?.len(),
            epsilon: file.real("qwen35.attention.layer_norm_rms_epsilon")? as f32,
            transform: file.whole("prism.hadamard.block_size")?,
            linear_heads,
            shares: state_heads / linear_heads,
            heads: file.whole("qwen35.attention.head_count")?,
            key_value_heads: file.whole("qwen35.attention.head_count_kv")?,
            head_width: file.whole("qwen35.attention.key_length")?,
            turned: file.whole("qwen35.rope.dimension_count")?,
            turn_base: file.real("qwen35.rope.freq_base")? as f32,
        };
        let interval = file.whole("qwen35.full_attention_interval")?;
        let (width, feed) = (config.width, config.feed_width);
        let inner = state_heads * SIDE;
        let of_keys = linear_heads * SIDE;
        // The width of the full layers' results before their last product
        let all_heads = config.heads * config.head_width;
        let mut signs: Vec<Floats> = Vec::new();
        for length in file.wholes("prism.hadamard.sign_widths")? {
            let start = signs.last().map_or(0, |last| last.start + last.length);
            signs.push(Floats { start, length: (*length).max(0) as usize });
        }
        let count_of_signs = signs.last().map_or(0, |last| last.start + last.length);
        let has_signs = |width: usize| signs.iter().any(|signs| signs.length == width);
        let is_known = file.whole("qwen35.ssm.state_size")? == SIDE
            && file.whole("qwen35.ssm.conv_kernel")? == 4
            && file.whole("qwen35.attention.value_length")? == config.head_width
            && config.shares * linear_heads == state_heads
            // The inputs of `ssm_out` have the heads that share a key side by side.
            && (config.shares == 1 || file.whole("prism.hadamard.gdn_v_grouped").unwrap_or(0) == 1)
            && file.text("prism.hadamard.transform")? == b"normalized-sylvester-walsh-hadamard"
            && config.transform.is_power_of_two()
            && config.transform % SIDE == 0
            && config.transform % config.head_width == 0
            && signs.iter().all(|signs| signs.length > 0 && signs.length % config.transform == 0)
            && [width, inner, all_heads, feed].iter().all(|width| has_signs(*width))
            && width % config.transform == 0
            && config.heads % config.key_value_heads == 0
            && config.head_width % 64 == 0
            && draft_layers <= 1
            && (draft_layers == 0 || feed >= 2 * width)
            && interval > 0;
        if !is_known {
            return Err("the model has a shape that this engine doesn't know".to_string());
        }
        let mut layout = Layout { file, planes, matrices: Vec::new(), words: 0, tensors: Vec::new(), floats: count_of_signs };
        let has_output = file.tensors.contains_key("output.weight");
        let output_name = if has_output { "output.weight" } else { "token_embd.weight" };
        let output = layout.matrix(output_name, width, config.vocabulary)?;
        let norm = layout.floats("output_norm.weight", width)?;
        let mut layers = Vec::new();
        for index in 0..config.layers {
            let name = |part: &str| format!("blk.{index}.{part}");
            let mixer = if (index + 1) % interval == 0 {
                layout.full(&name, &config, Source::Ternary)?
            } else {
                Mixer::Linear {
                    joint: layout.matrix(&name("attn_qkv.weight"), width, 2 * of_keys + inner)?,
                    gate: layout.matrix(&name("attn_gate.weight"), width, inner)?,
                    out: layout.matrix(&name("ssm_out.weight"), inner, width)?,
                    alpha: layout.floats(&name("ssm_alpha.weight"), width * state_heads)?,
                    beta: layout.floats(&name("ssm_beta.weight"), width * state_heads)?,
                    convolution: layout.floats(&name("ssm_conv1d.weight"), 4 * (2 * of_keys + inner))?,
                    bias: layout.floats(&name("ssm_dt.bias"), state_heads)?,
                    slope: layout.floats(&name("ssm_a"), state_heads)?,
                    norm: layout.floats(&name("ssm_norm.weight"), SIDE)?,
                }
            };
            layers.push(layout.block(&name, mixer, &config, Source::Ternary)?);
        }
        let draft_tokens = if draft_layers == 0 { 0 } else { DRAFT_TOKENS.min(config.vocabulary) };
        let mut draft = None;
        if draft_layers == 1 {
            let name = |part: &str| format!("blk.{}.{part}", config.layers);
            let mixer = layout.full(&name, &config, Source::Dense(0))?;
            draft = Some(Draft {
                token_norm: layout.floats(&name("nextn.enorm.weight"), width)?,
                hidden_norm: layout.floats(&name("nextn.hnorm.weight"), width)?,
                joint: layout.matrix_from(&name("nextn.eh_proj.weight"), 2 * width, width, width, Source::Dense(0))?,
                layer: layout.block(&name, mixer, &config, Source::Dense(0))?,
                norm: layout.floats(&name("nextn.shared_head_norm.weight"), width)?,
                head: layout.matrix_from(output_name, width, config.vocabulary, draft_tokens, Source::TernaryRows)?,
            });
        }
        let mut resident_words = layout.words;
        let mut embedding = output;
        if has_output {
            // The embedding begins where a hash does, so that a start can hash it without keeping it.
            resident_words = layout.words.next_multiple_of(PARTS_WORDS);
            layout.words = resident_words;
            embedding = layout.matrix("token_embd.weight", width, config.vocabulary)?;
        }
        let Layout { matrices, words, tensors, floats, .. } = layout;
        let has_short_rates = tensors.iter().any(|tensor| tensor.is_short);
        if tensors.iter().any(|tensor| tensor.is_short != (has_short_rates && (tensor.name.ends_with("ssm_alpha.weight") || tensor.name.ends_with("ssm_beta.weight")))) {
            return Err("the model has short floats where this engine doesn't know them".to_string());
        }
        Ok(Model { config, layers, draft, draft_tokens, embedding, output, norm, signs, matrices, words, resident_words, has_short_rates, tensors, floats })
    }

    /// The signs for the inputs of a matrix with this many weights in a row. If the file has none for this width, they are
    /// the first ones of a larger width: only the draft layer has such a matrix, whose rows `planes` makes with them.
    pub fn signs_for(&self, weights: usize) -> Floats {
        for signs in &self.signs {
            if signs.length == weights {
                return *signs;
            }
        }
        let widest = self.signs[self.signs.len() - 1];
        assert!(weights <= widest.length);
        Floats { start: widest.start, length: weights }
    }

    /// The floats that don't come from a tensor of floats: the signs of the transforms.
    pub fn signs_of(&self, file: &Gguf) -> Result<Vec<f32>, String> {
        let values = file.wholes("prism.hadamard.sign_values")?;
        if values.len() != self.signs.iter().map(|signs| signs.length).sum::<usize>() {
            return Err("the file has a wrong number of signs".to_string());
        }
        let mut signs = Vec::new();
        for value in values {
            signs.push(if *value < 0 { -1.0 } else { 1.0 });
        }
        Ok(signs)
    }
}

/// Puts a convolution's weights by age and then by channel, since the file has them by channel and then by age.
pub fn order_convolutions(model: &Model, floats: &mut [f32]) {
    for layer in &model.layers {
        if let Mixer::Linear { convolution, .. } = &layer.mixer {
            let part = &mut floats[convolution.start..convolution.start + convolution.length];
            let channels = part.len() / 4;
            let old = part.to_vec();
            for channel in 0..channels {
                for age in 0..4 {
                    part[age * channels + channel] = old[channel * 4 + age];
                }
            }
        }
    }
}
