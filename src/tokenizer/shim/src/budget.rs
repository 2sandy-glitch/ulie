// SPDX-License-Identifier: Apache-2.0
//! The time, output and size budget of one chat template render (ADR-0020).
//!
//! minijinja counts steps (fuel) by itself. Everything else a filter or the printing of a value can
//! use up is counted here. A render runs on one thread from start to end, so the budget is
//! thread-local: the filters and tests of a shared environment reach it without a handle.

use std::cell::Cell;
use std::fmt;
use std::time::Instant;

use minijinja::{Error, ErrorKind, State};

/// Which limit ended the render.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Hit {
    Steps,
    Output,
    Time,
    Size,
    Depth,
}

/// minijinja's price list: one step pays for 64 units, one byte of a printed list or dict costs 16.
const PRINTED_BYTES_PER_STEP: u64 = 4;

/// The clock is read once per this many ticks.
const TICKS_PER_CLOCK_READ: u32 = 256;

thread_local! {
    static DEADLINE: Cell<Option<Instant>> = const { Cell::new(None) };
    static TICKS: Cell<u32> = const { Cell::new(0) };
    static HIT: Cell<Option<Hit>> = const { Cell::new(None) };
    static MAX_TEXT: Cell<u64> = const { Cell::new(u64::MAX) };
    static WRITTEN: Cell<u64> = const { Cell::new(0) };
    static MAX_ITEMS: Cell<u64> = const { Cell::new(u64::MAX) };
}

/// Starts the budget of a render on this thread.
/// `deadline`: None when it is too far away for `Instant`. `max_items`: see `measure`.
pub fn start(deadline: Option<Instant>, max_output_bytes: u64, max_items: u64) {
    DEADLINE.set(deadline);
    TICKS.set(0);
    HIT.set(None);
    MAX_TEXT.set(max_output_bytes);
    WRITTEN.set(0);
    MAX_ITEMS.set(max_items);
}

pub fn hit() -> Option<Hit> {
    HIT.get()
}

pub fn max_items() -> u64 {
    MAX_ITEMS.get()
}

/// Notes the limit and returns the error that ends the render.
pub fn stop(hit: Hit) -> Error {
    HIT.set(Some(hit));
    Error::new(ErrorKind::InvalidOperation, "a limit of the chat template render was reached")
}

/// Checks the deadline.
pub fn check_clock() -> Result<(), Error> {
    if DEADLINE.get().is_some_and(|d| Instant::now() > d) {
        return Err(stop(Hit::Time));
    }
    Ok(())
}

/// One small piece of work: checks the deadline now and then.
#[inline]
pub fn tick() -> Result<(), Error> {
    let left = TICKS.get();
    if left > 0 {
        TICKS.set(left - 1);
        return Ok(());
    }
    TICKS.set(TICKS_PER_CLOCK_READ - 1);
    check_clock()
}

/// Counts text that a template prints, also into a `{% set %}` block or a macro result, which can
/// be printed again. So the bound is wider than the output limit: it is there for the memory. The
/// exact check of the output is at the end of the render.
pub fn count_printed(bytes: usize) -> Result<(), Error> {
    tick()?;
    let written = WRITTEN.get().saturating_add(bytes as u64);
    WRITTEN.set(written);
    if written > MAX_TEXT.get().saturating_mul(4).saturating_add(1 << 20) {
        return Err(stop(Hit::Output));
    }
    Ok(())
}

/// Text made from one list or dict (`tojson`, printing, `~`, `string`). Stops at the output limit,
/// at the deadline, and when the steps that are left cannot pay for the text (minijinja only takes
/// them when the text is complete).
pub struct Text {
    buf: String,
    max: u64,
    max_hit: Hit,
}

impl Text {
    pub fn new(state: &State) -> Text {
        let payable = state
            .fuel_levels()
            .map_or(u64::MAX, |(_, left)| left.saturating_mul(PRINTED_BYTES_PER_STEP));
        let output = MAX_TEXT.get();
        let (max, max_hit) =
            if payable < output { (payable, Hit::Steps) } else { (output, Hit::Output) };
        Text { buf: String::new(), max, max_hit }
    }

    pub fn push(&mut self, text: &str) -> Result<(), Error> {
        tick()?;
        if (self.buf.len() as u64).saturating_add(text.len() as u64) > self.max {
            return Err(stop(self.max_hit));
        }
        self.buf.push_str(text);
        Ok(())
    }

    /// `write!` into the text; the error is the limit that was reached.
    pub fn print(&mut self, args: fmt::Arguments) -> Result<(), Error> {
        fmt::Write::write_fmt(self, args).map_err(|_| match hit() {
            Some(hit) => stop(hit),
            None => Error::new(ErrorKind::InvalidOperation, "cannot print a value"),
        })
    }

    pub fn into_string(self) -> String {
        self.buf
    }
}

impl fmt::Write for Text {
    fn write_str(&mut self, text: &str) -> fmt::Result {
        self.push(text).map_err(|_| fmt::Error)
    }
}
