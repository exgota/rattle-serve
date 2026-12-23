//! The header of a GGUF file: its settings, its vocabulary and where its tensors are.

use std::collections::HashMap;
use std::fs::File;
use std::io::Read;

pub const TYPE_F32: u32 = 0;
/// Q8_0: a scale as a half and 32 signed bytes.
pub const TYPE_Q8_0: u32 = 8;
pub const TYPE_Q4_K: u32 = 12;
pub const TYPE_Q6_K: u32 = 14;
/// The upper halves of floats.
pub const TYPE_BF16: u32 = 30;
pub const TYPE_PTQ1: u32 = 143;

/// A setting. Texts are places in the header, since a vocabulary has hundreds of thousands of them.
pub enum Value {
    Whole(i64),
    Real(f64),
    Text(usize, usize),
    Wholes(Vec<i64>),
    Reals(Vec<f64>),
    Texts(Vec<(u32, u32)>),
}

#[derive(Clone)]
pub struct Tensor {
    pub dimensions: Vec<usize>,
    pub kind: u32,
    /// Where it starts in the file.
    pub offset: u64,
}

pub struct Gguf {
    pub bytes: Vec<u8>,
    pub values: HashMap<String, Value>,
    pub tensors: HashMap<String, Tensor>,
    pub names: Vec<String>,
    pub file_size: u64,
}

struct Cursor<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl<'a> Cursor<'a> {
    fn number(&mut self, size: usize) -> Option<u64> {
        let part = self.bytes.get(self.at..self.at.checked_add(size)?)?;
        self.at += size;
        let mut value = 0u64;
        for (index, byte) in part.iter().enumerate() {
            value |= (*byte as u64) << (8 * index);
        }
        Some(value)
    }

    fn text(&mut self) -> Option<(usize, usize)> {
        let length = self.number(8)? as usize;
        let start = self.at;
        let end = start.checked_add(length)?;
        if end > self.bytes.len() {
            return None;
        }
        self.at = end;
        Some((start, end))
    }

    fn name(&mut self) -> Option<String> {
        let (start, end) = self.text()?;
        String::from_utf8(self.bytes[start..end].to_vec()).ok()
    }

    fn whole(&mut self, kind: u64) -> Option<i64> {
        Some(match kind {
            0 | 7 => self.number(1)? as i64,
            1 => self.number(1)? as u8 as i8 as i64,
            2 => self.number(2)? as i64,
            3 => self.number(2)? as u16 as i16 as i64,
            4 => self.number(4)? as i64,
            5 => self.number(4)? as u32 as i32 as i64,
            10 | 11 => self.number(8)? as i64,
            _ => return None,
        })
    }

    fn real(&mut self, kind: u64) -> Option<f64> {
        if kind == 6 { Some(f32::from_bits(self.number(4)? as u32) as f64) } else { Some(f64::from_bits(self.number(8)?)) }
    }

    fn value(&mut self) -> Option<Value> {
        let kind = self.number(4)?;
        if kind == 8 {
            let (start, end) = self.text()?;
            return Some(Value::Text(start, end));
        }
        if kind == 6 || kind == 12 {
            return Some(Value::Real(self.real(kind)?));
        }
        if kind != 9 {
            return Some(Value::Whole(self.whole(kind)?));
        }
        let element = self.number(4)?;
        let count = self.number(8)? as usize;
        if count > self.bytes.len() {
            return None;
        }
        if element == 8 {
            let mut all = Vec::with_capacity(count);
            for _ in 0..count {
                let (start, end) = self.text()?;
                all.push((start as u32, end as u32));
            }
            return Some(Value::Texts(all));
        }
        if element == 6 || element == 12 {
            let mut all = Vec::with_capacity(count);
            for _ in 0..count {
                all.push(self.real(element)?);
            }
            return Some(Value::Reals(all));
        }
        let mut all = Vec::with_capacity(count);
        for _ in 0..count {
            all.push(self.whole(element)?);
        }
        Some(Value::Wholes(all))
    }
}

/// What a header has, or nothing if these bytes end before it does.
fn parse(bytes: &[u8]) -> Option<(HashMap<String, Value>, HashMap<String, Tensor>, Vec<String>, usize)> {
    let mut cursor = Cursor { bytes, at: 8 };
    let tensor_count = cursor.number(8)? as usize;
    let value_count = cursor.number(8)? as usize;
    let mut values = HashMap::new();
    for _ in 0..value_count {
        let name = cursor.name()?;
        let value = cursor.value()?;
        values.insert(name, value);
    }
    let mut tensors = HashMap::new();
    let mut names = Vec::new();
    for _ in 0..tensor_count {
        let name = cursor.name()?;
        let mut dimensions = Vec::new();
        for _ in 0..cursor.number(4)? {
            dimensions.push(cursor.number(8)? as usize);
        }
        let kind = cursor.number(4)? as u32;
        let offset = cursor.number(8)?;
        names.push(name.clone());
        tensors.insert(name, Tensor { dimensions, kind, offset });
    }
    Some((values, tensors, names, cursor.at))
}

/// Reads up to `length` more bytes of a file.
pub fn read_up_to(file: &mut File, to: &mut Vec<u8>, length: usize) -> Result<(), String> {
    let start = to.len();
    to.resize(start + length, 0);
    let mut done = start;
    while done < to.len() {
        match file.read(&mut to[done..]) {
            Ok(0) => break,
            Ok(count) => done += count,
            Err(_) => return Err("a file can't be read".to_string()),
        }
    }
    to.truncate(done);
    Ok(())
}

impl Gguf {
    pub fn open(path: &str) -> Result<Gguf, String> {
        let Ok(mut file) = File::open(path) else { return Err(format!("{path} can't be opened")) };
        let file_size = match file.metadata() {
            Ok(metadata) => metadata.len(),
            Err(_) => return Err(format!("{path} has no size")),
        };
        let mut bytes = Vec::new();
        let mut length = 12 << 20;
        loop {
            let before = bytes.len();
            read_up_to(&mut file, &mut bytes, length)?;
            if bytes.len() < 24 || bytes[..4] != *b"GGUF" || bytes[4] != 3 {
                return Err(format!("{path} isn't a GGUF file of version 3"));
            }
            if let Some((values, mut tensors, names, end)) = parse(&bytes) {
                let alignment = match values.get("general.alignment") {
                    Some(Value::Whole(size)) if *size > 0 => *size as usize,
                    _ => 32,
                };
                let data = end.div_ceil(alignment) * alignment;
                for name in &names {
                    if let Some(tensor) = tensors.get_mut(name) {
                        tensor.offset += data as u64;
                    }
                }
                bytes.truncate(end);
                return Ok(Gguf { bytes, values, tensors, names, file_size });
            }
            if bytes.len() == before {
                return Err(format!("{path} has a header that ends too early"));
            }
            length = bytes.len();
        }
    }

    pub fn whole(&self, name: &str) -> Result<usize, String> {
        match self.values.get(name) {
            Some(Value::Whole(value)) if *value >= 0 => Ok(*value as usize),
            _ => Err(format!("the file has no {name}")),
        }
    }

    pub fn real(&self, name: &str) -> Result<f64, String> {
        match self.values.get(name) {
            Some(Value::Real(value)) => Ok(*value),
            _ => Err(format!("the file has no {name}")),
        }
    }

    pub fn wholes(&self, name: &str) -> Result<&[i64], String> {
        match self.values.get(name) {
            Some(Value::Wholes(values)) => Ok(values),
            _ => Err(format!("the file has no {name}")),
        }
    }

    pub fn texts(&self, name: &str) -> Result<&[(u32, u32)], String> {
        match self.values.get(name) {
            Some(Value::Texts(places)) => Ok(places),
            _ => Err(format!("the file has no {name}")),
        }
    }

    pub fn text(&self, name: &str) -> Result<&[u8], String> {
        match self.values.get(name) {
            Some(Value::Text(start, end)) => Ok(&self.bytes[*start..*end]),
            _ => Err(format!("the file has no {name}")),
        }
    }

    pub fn tensor(&self, name: &str) -> Result<&Tensor, String> {
        match self.tensors.get(name) {
            Some(tensor) => Ok(tensor),
            None => Err(format!("the file has no tensor {name}")),
        }
    }
}
