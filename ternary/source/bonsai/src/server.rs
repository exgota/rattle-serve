//! An HTTP server for chat requests in OpenAI's format, one reply at a time.
//!
//! `HANDLERS` threads take connections. Each one reads a request, makes tokens of it, puts them in a queue and sends what the
//! engine gives back, so a slow client holds up nobody but itself. The engine's threads run the requests in turn, and sleep
//! when there are none. Each request starts from an empty state, exactly as a prompt on the command line does.
//!
//! What bytes mean, and which bytes to answer, is in the crate `chat_protocol`, which is proved never to panic.

use crate::cache::Weights;
use crate::engine::{Memory, Worker};
use crate::gguf::Gguf;
use crate::model::Model;
use crate::team::Team;
use crate::tokenizer::Tokenizer;
use crate::{Options, continue_prompt, start};
use chat_protocol::{Answer, Chunks, Counts, Head, MOST_HEAD, Refusal, Reply, Request, Route, Template};
use std::collections::VecDeque;
use std::io::{ErrorKind, Read, Write};
use std::net::{Shutdown, SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

/// The threads that take connections, and the most requests that wait or run. So some threads are always left for the
/// others, such as `/health`.
const HANDLERS: usize = 48;
const MOST_JOBS: usize = 16;

/// In milliseconds: how long a client may take to send a request, and to take in a part of the answer.
const PATIENCE: u64 = 10_000;
/// How often to look whether a client that waits is still there.
const LOOK: u64 = 250;
/// How long to read on after an answer, so that closing doesn't cut it off on its way.
const FAREWELL: u64 = 1_000;

/// A request on its way through the engine.
struct Job {
    tokens: Vec<u32>,
    limit: usize,
    stops: Vec<Vec<u8>>,
    /// Set once the client is gone.
    is_abandoned: AtomicBool,
    progress: Mutex<Progress>,
    changed: Condvar,
}

/// What the engine has for the handler.
#[derive(Default)]
struct Progress {
    /// How many batches the engine has run.
    turns: usize,
    text: Vec<u8>,
    end: Option<Ending>,
}

#[derive(Clone, Copy)]
struct Ending {
    is_cut: bool,
    counts: Counts,
}

impl Job {
    fn show(&self, text: &[u8], end: Option<Ending>) {
        let mut progress = self.progress.lock().unwrap();
        progress.turns = progress.turns.wrapping_add(1);
        progress.text.extend_from_slice(text);
        progress.end = end;
        self.changed.notify_one();
    }
}

struct Service<'a> {
    options: &'a Options,
    tokenizer: &'a Tokenizer,
    template: Template,
    name: String,
    listener: TcpListener,
    created: u64,
    serial: AtomicU64,
    /// Held while a request becomes tokens. One at a time bounds the memory that this takes.
    reading: Mutex<()>,
    queue: Mutex<VecDeque<Arc<Job>>>,
    arrived: Condvar,
    /// The request that the engine's threads run now, and its number.
    current: Mutex<(usize, Option<Arc<Job>>)>,
    posted: Condvar,
    /// Whether the engine's threads stop this reply. Thread 0 writes it before a meeting, and all read it after that.
    is_over: AtomicBool,
}

fn seconds_now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|time| time.as_secs()).unwrap_or(0)
}

/// A line for the operator. That nobody reads it is no reason to stop.
fn log(line: &str) {
    let _ = std::io::stderr().write_all(format!("{line}\n").as_bytes());
}

pub fn serve(options: &Options, file: &Gguf, model: &Model, weights: &Weights, tokenizer: &Tokenizer) -> Result<(), String> {
    let Some(template) = chat_protocol::known_template(file.text("tokenizer.chat_template")?) else {
        return Err("the model has a chat template that this server doesn't know".to_string());
    };
    let name = if options.alias.is_empty() { String::from_utf8_lossy(file.text("general.name")?).to_string() } else { options.alias.clone() };
    let address = SocketAddr::new(options.host, options.port);
    let Ok(listener) = TcpListener::bind(address) else { return Err(format!("{address} can't be listened on")) };
    let Ok(address) = listener.local_addr() else { return Err("the socket has no address".to_string()) };
    let service = Service {
        options,
        tokenizer,
        template,
        name,
        listener,
        created: seconds_now(),
        serial: AtomicU64::new(0),
        reading: Mutex::new(()),
        queue: Mutex::new(VecDeque::new()),
        arrived: Condvar::new(),
        current: Mutex::new((0, None)),
        posted: Condvar::new(),
        is_over: AtomicBool::new(false),
    };
    let team = Team::new(options.threads);
    let memory = Memory::new(model);
    let depth = if model.draft.is_some() { options.depth } else { 0 };
    println!("serving {} at http://{address}, {} tokens of context, {} threads, drafts of up to {depth} tokens", service.name, options.context, options.threads);
    let _ = std::io::stdout().flush();
    std::thread::scope(|scope| {
        for thread in 0..options.threads {
            let (service, team, memory) = (&service, &team, &memory);
            scope.spawn(move || {
                let mut worker = Worker::new(model, weights, team, memory, thread, options.checks_sums);
                let mut number = 0;
                loop {
                    if thread == 0 {
                        service.post(service.next_job());
                    }
                    let job = service.current_job(&mut number);
                    service.run(&mut worker, team, thread == 0, depth, &job);
                }
            });
        }
        for _ in 0..HANDLERS {
            let service = &service;
            scope.spawn(move || {
                loop {
                    match service.listener.accept() {
                        Ok((mut stream, _)) => service.handle(&mut stream),
                        // Such as too many open files
                        Err(_) => std::thread::sleep(Duration::from_millis(20)),
                    }
                }
            });
        }
    });
    Ok(())
}

// ---- The engine's threads

impl Service<'_> {
    /// Sleeps until a request waits whose client is still there.
    fn next_job(&self) -> Arc<Job> {
        let mut queue = self.queue.lock().unwrap();
        loop {
            while let Some(job) = queue.pop_front() {
                if !job.is_abandoned.load(Ordering::Relaxed) {
                    return job;
                }
            }
            queue = self.arrived.wait(queue).unwrap();
        }
    }

    fn post(&self, job: Arc<Job>) {
        let mut current = self.current.lock().unwrap();
        *current = (current.0.wrapping_add(1), Some(job));
        self.posted.notify_all();
    }

    /// Sleeps until there is a request after number `number`. No thread can miss one, since all have to run each of them.
    fn current_job(&self, number: &mut usize) -> Arc<Job> {
        let mut current = self.current.lock().unwrap();
        loop {
            if current.0 != *number {
                if let Some(job) = &current.1 {
                    *number = current.0;
                    return job.clone();
                }
            }
            current = self.posted.wait(current).unwrap();
        }
    }

    /// Tells all threads whether thread 0 wants to go on. They have to call it together, so that they stay in step.
    fn agree(&self, team: &Team, is_first: bool, goes_on: bool) -> bool {
        if is_first {
            self.is_over.store(!goes_on, Ordering::Relaxed);
        }
        team.meet();
        !self.is_over.load(Ordering::Relaxed)
    }

    /// Runs a request from an empty state, in step with the other threads.
    fn run(&self, worker: &mut Worker, team: &Team, is_first: bool, depth: usize, job: &Job) {
        let is_there = || !job.is_abandoned.load(Ordering::Relaxed);
        let begin = Instant::now();
        let first = start(worker, &job.tokens, self.options.batch, depth > 0, || {
            if is_first {
                job.show(b"", None);
            }
            self.agree(team, is_first, is_there())
        });
        let Some(first) = first else { return };
        let reading = begin.elapsed().as_nanos() as u64;
        let begin = Instant::now();
        let mut reply = Reply::new(job.stops.clone());
        let mut made = 0;
        let mut has_ended = false;
        let (_, counts) = continue_prompt(worker, first, depth, self.options, job.limit, self.tokenizer.end, |tokens| {
            if is_first {
                let mut text = Vec::new();
                for token in tokens {
                    made += 1;
                    has_ended = self.tokenizer.is_end(*token);
                    if !has_ended {
                        reply.take(&self.tokenizer.decode(&[*token]), &mut text);
                    }
                    if has_ended || reply.is_stopped {
                        break;
                    }
                }
                job.show(&text, None);
            }
            self.agree(team, is_first, is_there() && !has_ended && !reply.is_stopped)
        });
        if is_first {
            let mut text = Vec::new();
            reply.finish(&mut text);
            let counts = Counts { prompt: job.tokens.len(), reply: made, drafted: counts.drafted, accepted: counts.accepted, reading, writing: begin.elapsed().as_nanos() as u64 };
            job.show(&text, Some(Ending { is_cut: !has_ended && !reply.is_stopped, counts }));
        }
    }
}

// ---- The handlers of connections. Those that give an `Option` give nothing once the client is gone.

impl Service<'_> {
    fn handle(&self, stream: &mut TcpStream) {
        let _ = stream.set_nodelay(true);
        let _ = stream.set_write_timeout(Some(Duration::from_millis(PATIENCE)));
        let mut data = Vec::new();
        let is_answered = match self.receive(stream, &mut data) {
            Some(Ok((head, body))) => match head.route {
                Route::Health => stream.write_all(&chat_protocol::health()).is_ok(),
                Route::Models => stream.write_all(&chat_protocol::models(self.name.as_bytes(), self.created, self.options.context)).is_ok(),
                Route::Chat => self.chat(stream, &head, &body).is_some(),
            },
            Some(Err(refusal)) => stream.write_all(&chat_protocol::refusal(&refusal, chat_protocol::is_for_head(&data))).is_ok(),
            None => false,
        };
        if is_answered {
            say_goodbye(stream);
        }
    }

    /// Reads a request within `PATIENCE`. `data` gets all of its bytes that came.
    fn receive(&self, stream: &mut TcpStream, data: &mut Vec<u8>) -> Option<Result<(Head, Vec<u8>), Refusal>> {
        let begin = Instant::now();
        let late = || Some(Err(Refusal::new(408, b"The request took too long to arrive")));
        let mut looked = 0;
        let end = loop {
            if let Some(at) = data.get(looked..).and_then(|rest: &[u8]| rest.windows(4).position(|four| four == b"\r\n\r\n")) {
                break looked + at;
            }
            looked = data.len().saturating_sub(3);
            // Up to three bytes more may be the start of the empty line that ends a head of just this size.
            if data.len() > MOST_HEAD + 3 {
                break data.len();
            }
            if !read_some(stream, data, begin)? {
                return if data.is_empty() { None } else { late() };
            }
        };
        if end > MOST_HEAD {
            return Some(Err(Refusal::new(431, b"The headers are over 16384 bytes")));
        }
        let head = match chat_protocol::read_head(data.get(..end)?, self.options.key.as_bytes()) {
            Ok(head) => head,
            Err(refusal) => return Some(Err(refusal)),
        };
        let start = end + 4;
        if head.waits && data.len() == start && (head.is_chunked || head.length > 0) {
            stream.write_all(chat_protocol::continuation()).ok()?;
        }
        if head.is_chunked {
            let mut chunks = Chunks::new(start);
            loop {
                match chunks.read(data) {
                    Ok(true) => return Some(Ok((head, chunks.into_body()))),
                    Ok(false) => {}
                    Err(refusal) => return Some(Err(refusal)),
                }
                if !read_some(stream, data, begin)? {
                    return late();
                }
            }
        }
        let whole = start + head.length;
        while data.len() < whole {
            if !read_some(stream, data, begin)? {
                return late();
            }
        }
        let body = data.get(start..whole)?.to_vec();
        Some(Ok((head, body)))
    }

    /// Makes a job of a request, or says why not.
    fn prepare(&self, request: Request) -> Result<Job, Refusal> {
        if !request.model.is_empty() && request.model != self.name.as_bytes() {
            let mut refusal = Refusal::new(404, format!("This server only has the model {}", self.name).as_bytes());
            refusal.code = b"model_not_found";
            return Err(refusal);
        }
        let pieces = chat_protocol::render(&request.messages, self.template)?;
        let mut parts = Vec::new();
        for piece in &pieces {
            let Ok(text) = std::str::from_utf8(&piece.text) else { return Err(Refusal::new(400, b"A message isn't UTF-8")) };
            parts.push((piece.is_content, text));
        }
        let tokens = self.tokenizer.encode_parts(&parts);
        let context = self.options.context;
        let limit = request.limit.unwrap_or(context.saturating_sub(tokens.len()).max(1));
        if tokens.len().saturating_add(limit) > context {
            let reason = format!("The prompt has {} tokens and the reply may have {limit}, but the context is {context} tokens", tokens.len());
            let mut refusal = Refusal::new(400, reason.as_bytes());
            refusal.code = b"context_length_exceeded";
            return Err(refusal);
        }
        Ok(Job { tokens, limit, stops: request.stops, is_abandoned: AtomicBool::new(false), progress: Mutex::new(Progress::default()), changed: Condvar::new() })
    }

    /// Puts a job in the queue, unless that is full.
    fn queue_up(&self, job: &Arc<Job>) -> bool {
        let mut queue = self.queue.lock().unwrap();
        queue.retain(|job| !job.is_abandoned.load(Ordering::Relaxed));
        if queue.len() >= MOST_JOBS - 1 {
            return false;
        }
        queue.push_back(job.clone());
        self.arrived.notify_one();
        true
    }

    fn chat(&self, stream: &mut TcpStream, head: &Head, body: &[u8]) -> Option<()> {
        let made = {
            let _turn = self.reading.lock().unwrap();
            chat_protocol::read_request(body).and_then(|request| {
                let (streams, has_usage) = (request.streams, request.has_usage);
                Ok((self.prepare(request)?, streams, has_usage))
            })
        };
        let (job, streams, has_usage) = match made {
            Ok((job, streams, has_usage)) => (Arc::new(job), streams, has_usage),
            Err(refusal) => return stream.write_all(&chat_protocol::refusal(&refusal, false)).ok(),
        };
        if !self.queue_up(&job) {
            return stream.write_all(&chat_protocol::refusal(&Refusal::new(503, b"Too many requests are waiting"), false)).ok();
        }
        let serial = self.serial.fetch_add(1, Ordering::Relaxed);
        let answer = Answer::new(self.name.as_bytes(), seconds_now(), serial, streams, has_usage, head.is_new);
        let ending = deliver(stream, &job, &answer, streams, head.is_new);
        match &ending {
            Some(Ending { is_cut, counts }) => log(&format!(
                "request {serial}: prompt {} tokens in {:.3} s, reply {} tokens in {:.3} s, drafts accepted {} of {}, {}",
                counts.prompt, counts.reading as f64 / 1e9, counts.reply, counts.writing as f64 / 1e9, counts.accepted, counts.drafted, if *is_cut { "length" } else { "stop" }
            )),
            None => {
                job.is_abandoned.store(true, Ordering::Relaxed);
                log(&format!("request {serial}: prompt {} tokens, the client left", job.tokens.len()));
            }
        }
        ending.map(|_| ())
    }
}

/// Reads what is there, or waits for it. False says that the time is over.
fn read_some(stream: &mut TcpStream, data: &mut Vec<u8>, begin: Instant) -> Option<bool> {
    let left = Duration::from_millis(PATIENCE).saturating_sub(begin.elapsed());
    if left.is_zero() {
        return Some(false);
    }
    stream.set_read_timeout(Some(left)).ok()?;
    let mut buffer = [0u8; 8192];
    match stream.read(&mut buffer) {
        Ok(0) => None,
        Ok(count) => {
            data.extend_from_slice(buffer.get(..count)?);
            Some(true)
        }
        Err(error) if error.kind() == ErrorKind::WouldBlock || error.kind() == ErrorKind::TimedOut => Some(false),
        Err(error) if error.kind() == ErrorKind::Interrupted => Some(true),
        Err(_) => None,
    }
}

/// Sends a reply as the engine makes it.
fn deliver(stream: &mut TcpStream, job: &Job, answer: &Answer, streams: bool, is_new: bool) -> Option<Ending> {
    let mut all = Vec::new();
    let (mut seen, mut has_started, mut is_probed) = (0, false, false);
    loop {
        let (text, end) = {
            let mut progress = job.progress.lock().unwrap();
            if progress.turns == seen {
                progress = job.changed.wait_timeout(progress, Duration::from_millis(LOOK)).unwrap().0;
            }
            seen = progress.turns;
            (std::mem::take(&mut progress.text), progress.end)
        };
        if streams && !has_started && seen > 0 {
            stream.write_all(&answer.start()).ok()?;
            has_started = true;
        }
        if !streams {
            all.extend_from_slice(&text);
        } else if !text.is_empty() {
            stream.write_all(&answer.text(&text)).ok()?;
        }
        if let Some(end) = end {
            stream.write_all(&answer.end(&all, end.is_cut, &end.counts)).ok()?;
            return Some(end);
        }
        if streams && !text.is_empty() {
            continue;
        }
        // Nothing went out that would have failed if the client were gone.
        if !has_closed(stream)? {
            continue;
        }
        // It won't send any more. It may still read, and only sending something tells.
        if streams {
            if !has_started {
                stream.write_all(&answer.start()).ok()?;
                has_started = true;
            }
            stream.write_all(&answer.comment()).ok()?;
        } else if is_new && !is_probed {
            stream.write_all(chat_protocol::continuation()).ok()?;
            is_probed = true;
        } else if stream.take_error().ok()?.is_some() {
            return None;
        }
    }
}

/// Whether the client has closed its side, without waiting.
fn has_closed(stream: &TcpStream) -> Option<bool> {
    stream.set_nonblocking(true).ok()?;
    let mut byte = [0u8; 1];
    let peeked = stream.peek(&mut byte);
    stream.set_nonblocking(false).ok()?;
    match peeked {
        Ok(count) => Some(count == 0),
        Err(error) if error.kind() == ErrorKind::WouldBlock || error.kind() == ErrorKind::Interrupted => Some(false),
        Err(_) => None,
    }
}

/// Ends the answer, and reads what the client still sends. Closing before that would reset the connection, and the client
/// could lose the answer.
fn say_goodbye(stream: &mut TcpStream) {
    if stream.shutdown(Shutdown::Write).is_err() {
        return;
    }
    let begin = Instant::now();
    let mut buffer = [0u8; 8192];
    loop {
        let left = Duration::from_millis(FAREWELL).saturating_sub(begin.elapsed());
        if left.is_zero() || stream.set_read_timeout(Some(left)).is_err() {
            return;
        }
        match stream.read(&mut buffer) {
            Ok(count) if count > 0 => {}
            _ => return,
        }
    }
}
