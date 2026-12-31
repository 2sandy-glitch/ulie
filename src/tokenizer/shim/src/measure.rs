// SPDX-License-Identifier: Apache-2.0
//! Keeps the lists and dicts of a chat template small and flat enough to work with.
//!
//! minijinja prints, compares, hashes and drops values with recursion and without a look at its
//! limits (upstream issues 1074, 1075, 1107 and 1113). A template can build a value that holds
//! itself, one that is 100,000 levels deep, or one that stands for 2^30 items in a few bytes. Each
//! of the operations then overflows the stack or runs for hours.
//!
//! So such values are stopped where they are made. `instrument` adds checks to the compiled
//! template, after every instruction that can make a list or dict, and these rules hold for
//! every value a template can reach:
//!  - a list or dict is at most `MAX_DEPTH` levels deep and stands for at most
//!    `budget::max_items()` items;
//!  - it is a plain one, not a lazy view on another one (views of views recurse as well);
//!  - it holds only text, numbers, lists and dicts. A namespace, the `loop` object, a macro or a
//!    function can be in a variable or an argument, but not in a list, a dict or a namespace, so
//!    no value can hold itself.

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::sync::{Arc, OnceLock};

use minijinja::machinery::{Instruction, Instructions};
use minijinja::value::{DynObject, Enumerator, Object, ObjectRepr, Tuple, ValueKind};
use minijinja::{Environment, Error, ErrorKind, State, Value};

use crate::budget::{self, Hit};

/// A request is at most 64 levels deep (chat_template.cpp), so a template can add some.
pub const MAX_DEPTH: usize = 200;
/// Items a list or dict may stand for; one per byte of the request if that is more.
pub const MIN_MAX_ITEMS: u64 = 1 << 18;
/// This many bytes of a string count as one more item.
const BYTES_PER_ITEM: usize = 16;
/// A namespace with more attributes than this is measured as a whole on every `set`.
const SMALL_NAMESPACE: usize = 8;

// No template can write these names.
const MEASURE: &str = "\0measure";
const LOOK: &str = "\0look";
const CLOCK: &str = "\0clock";
const STORE: &str = "\0store";
const CONCAT: &str = "\0concat";
const ADD: &str = "\0add";
const SLICED: &str = "\0sliced";
const IS_OBJECT: &str = "\0object";

/// `minijinja::compiler::instructions::MAX_LOCALS`, which is private.
const MAX_LOCALS: usize = 50;

/// The type of the dicts minijinja builds; it has no public name.
fn plain_dict_type() -> &'static str {
    static NAME: OnceLock<&'static str> = OnceLock::new();
    NAME.get_or_init(|| {
        let dict: Value = serde_json::from_str("{}").unwrap_or_default();
        dict.as_object().map_or("", DynObject::type_name)
    })
}

pub fn is_namespace(object: &DynObject) -> bool {
    object.type_name().ends_with("::Namespace")
}

/// Objects that are used through a variable and stay as they are.
fn is_handle(object: &DynObject) -> bool {
    let name = object.type_name();
    object.repr() == ObjectRepr::Plain
        || ["::Namespace", "::Loop", "::Macro"].iter().any(|kind| name.ends_with(kind))
}

/// Can this object be an item of a list, a dict or a namespace? Only the known dict types can: a
/// namespace, a macro and the loop object also look like dicts.
fn can_be_item(object: &DynObject) -> bool {
    match object.repr() {
        ObjectRepr::Plain => false,
        ObjectRepr::Map => {
            object.type_name() == plain_dict_type() || object.downcast_ref::<Dict>().is_some()
        }
        _ => true,
    }
}

fn not_an_item() -> Error {
    Error::new(
        ErrorKind::InvalidOperation,
        "a list, a dict or a namespace can only hold text, numbers, lists and dicts, not a \
         namespace, a macro, a function or the loop object",
    )
}

/// What a list stands for.
#[derive(Clone, Copy)]
struct Size {
    items: u64,
    bytes: usize,
    levels: usize,
}

/// The sizes of the last lists measured. A list never changes, so a template that adds to a list
/// in a loop pays for the new items and not for the whole list each time. The entry keeps its list
/// alive, so no other list can get the same address.
#[derive(Default)]
struct Known {
    lists: [Option<(DynObject, Size)>; 8],
    next: usize,
}

/// A walk over fewer items is as cheap as remembering them.
const WORTH_KNOWING: u64 = 32;

thread_local! {
    static KNOWN: RefCell<Known> = RefCell::default();
}

fn address(object: &DynObject) -> Option<*const Vec<Value>> {
    object.downcast_ref::<Vec<Value>>().map(std::ptr::from_ref)
}

fn known_size(list: &Vec<Value>) -> Option<Size> {
    if (list.len() as u64) < WORTH_KNOWING {
        return None;
    }
    KNOWN.with_borrow(|known| {
        let mut entries = known.lists.iter().flatten();
        entries.find(|(o, _)| address(o) == Some(std::ptr::from_ref(list))).map(|(_, size)| *size)
    })
}

fn remember(list: &DynObject, size: Size) {
    if list.downcast_ref::<Vec<Value>>().map_or(0, Vec::len) as u64 >= WORTH_KNOWING {
        let old = KNOWN.with_borrow_mut(|known| {
            known.next = (known.next + 1) % known.lists.len();
            let next = known.next;
            known.lists[next].replace((list.clone(), size))
        });
        drop(old); // after the borrow ends
    }
}

/// Lets go of the lists of a render.
pub fn forget() {
    drop(KNOWN.take());
}

/// Counts what a value stands for.
#[derive(Default)]
struct Walk {
    items: u64,
    bytes: usize,
    deepest: usize,
}

impl Walk {
    fn check_size(&self) -> Result<(), Error> {
        if self.items + (self.bytes / BYTES_PER_ITEM) as u64 > budget::max_items() {
            return Err(budget::stop(Hit::Size));
        }
        Ok(())
    }

    fn check_depth(&self) -> Result<(), Error> {
        if self.deepest > MAX_DEPTH {
            return Err(budget::stop(Hit::Depth));
        }
        Ok(())
    }

    /// Counts one item, whose list or dict is on level `depth`. The caller checks the size.
    #[inline]
    fn count(&mut self, value: &Value, depth: usize) -> Result<(), Error> {
        self.items += 1;
        if let Some(object) = value.as_object() {
            if !can_be_item(object) {
                return Err(not_an_item());
            }
            return self.inside(object, depth + 1);
        }
        if let Some(text) = value.as_str() {
            self.bytes += text.len();
        }
        Ok(())
    }

    fn item(&mut self, value: &Value, depth: usize) -> Result<(), Error> {
        budget::tick()?;
        self.count(value, depth)?;
        self.check_size()
    }

    fn list(&mut self, object: &DynObject, list: &Vec<Value>, depth: usize) -> Result<(), Error> {
        if let Some(size) = known_size(list) {
            self.items += size.items;
            self.bytes += size.bytes;
            self.deepest = self.deepest.max(depth - 1 + size.levels);
            self.check_depth()?;
            return self.check_size();
        }
        let mut inner = Walk { deepest: depth, ..*self };
        for chunk in list.chunks(64) {
            budget::tick()?;
            chunk.iter().try_for_each(|item| inner.count(item, depth))?;
            inner.check_size()?;
        }
        let size = Size {
            items: inner.items - self.items,
            bytes: inner.bytes - self.bytes,
            levels: inner.deepest - depth + 1,
        };
        remember(object, size);
        *self = Walk { deepest: self.deepest.max(inner.deepest), ..inner };
        Ok(())
    }

    /// Counts the items of a list or dict on level `depth`.
    fn inside(&mut self, object: &DynObject, depth: usize) -> Result<(), Error> {
        self.deepest = self.deepest.max(depth);
        self.check_depth()?;
        if let Some(list) = object.downcast_ref::<Vec<Value>>() {
            return self.list(object, list, depth);
        }
        match object.repr() {
            ObjectRepr::Plain => Ok(()),
            ObjectRepr::Map => {
                for (key, item) in object.try_iter_pairs().into_iter().flatten() {
                    self.item(&key, depth)?;
                    self.item(&item, depth)?;
                }
                Ok(())
            }
            _ => object.try_iter().into_iter().flatten().try_for_each(|i| self.item(&i, depth)),
        }
    }
}

/// A dict that was a lazy view.
#[derive(Debug)]
struct Dict {
    index: BTreeMap<Value, usize>,
    pairs: Vec<(Value, Value)>,
}

impl Object for Dict {
    fn get_value(self: &Arc<Self>, key: &Value) -> Option<Value> {
        self.index.get(key).map(|i| self.pairs[*i].1.clone())
    }

    fn enumerate(self: &Arc<Self>) -> Enumerator {
        Enumerator::Values(self.pairs.iter().map(|(key, _)| key.clone()).collect())
    }
}

fn collect<T>(items: impl Iterator<Item = T>) -> Result<Vec<T>, Error> {
    let mut out = Vec::new();
    for item in items {
        budget::tick()?;
        if out.len() as u64 >= budget::max_items() {
            return Err(budget::stop(Hit::Size));
        }
        out.push(item);
    }
    Ok(out)
}

/// Takes the result of a filter, a call or a slice; gives back the same value as a plain one.
fn measure(state: &State, value: Value) -> Result<Value, Error> {
    // The call may have taken long, whatever came back.
    budget::check_clock()?;
    let Some(object) = value.as_object() else { return Ok(value) };
    let plain = match object.repr() {
        ObjectRepr::Seq | ObjectRepr::Iterable
            if object.downcast_ref::<Vec<Value>>().is_none()
                && object.downcast_ref::<Tuple>().is_none() =>
        {
            Some(Value::from(collect(value.try_iter()?)?))
        }
        ObjectRepr::Map if !is_handle(object) && !can_be_item(object) => {
            let pairs = collect(object.try_iter_pairs().into_iter().flatten())?;
            let index = pairs.iter().enumerate().map(|(i, (key, _))| (key.clone(), i)).collect();
            Some(Value::from_object(Dict { index, pairs }))
        }
        _ => None,
    };
    let value = plain.unwrap_or(value);
    look(state, &value)?;
    Ok(value)
}

/// Measures a new list or dict that stays as it is. Always true, because it runs as a test:
/// minijinja charges a filter for each byte of a string, and most `+` in a chat template join
/// strings.
fn look(state: &State, value: &Value) -> Result<bool, Error> {
    if let Some(object) = value.as_object() {
        let mut walk = Walk::default();
        walk.inside(object, 1)?;
        state.consume_fuel(walk.items / 64)?;
    }
    Ok(true)
}

/// Before a comparison or a lookup with this value. One of them ends soon, because the value was
/// measured when it was made, but a loop can run many.
fn clock(value: &Value) -> Result<bool, Error> {
    if value.as_object().is_some() {
        budget::check_clock()?;
    }
    Ok(true)
}

/// `{% set ns.x = value %}`: checks the value and gives both back to SetAttr. The value was
/// measured when it was made.
fn store(state: &State, value: Value, ns: Value) -> Result<Value, Error> {
    if value.as_object().is_some_and(|object| !can_be_item(object)) {
        return Err(not_an_item());
    }
    if ns.as_object().is_some_and(is_namespace) && ns.len().unwrap_or(0) > SMALL_NAMESPACE {
        look(state, &ns)?;
    }
    Ok(Value::from(vec![ns, value]))
}

/// `a + b` for two lists or two tuples; only called when `b` is a list, a tuple or a dict.
/// minijinja gives a lazy view on both. A list that grows in a loop is then a chain of views, and
/// each walk over it takes about 35 times longer than over a plain list.
fn add(state: &State, a: &Value, b: &Value) -> Result<Value, Error> {
    let is_list = |v: &Value| matches!(v.kind(), ValueKind::Seq | ValueKind::Iterable);
    let (Some(left), Some(right)) = (a.as_object(), b.as_object()) else {
        return Err(cannot_add(a, b));
    };
    if !is_list(a) || !is_list(b) || a.is_tuple() != b.is_tuple() {
        return Err(cannot_add(a, b));
    }
    budget::check_clock()?;
    // First the sizes: the result is not built when it is too large.
    let mut walk = Walk::default();
    walk.inside(left, 1)?;
    walk.inside(right, 1)?;
    walk.check_size()?;
    let mut items = Vec::with_capacity(a.len().unwrap_or(0) + b.len().unwrap_or(0));
    for side in [left, right] {
        match side.downcast_ref::<Vec<Value>>() {
            Some(list) => items.extend_from_slice(list),
            None => items.extend(collect(side.try_iter().into_iter().flatten())?),
        }
    }
    state.consume_fuel(items.len() as u64 / 64)?;
    if a.is_tuple() {
        return Ok(Value::from(Tuple::from(items)));
    }
    let sum = Value::from(items);
    if let Some(list) = sum.as_object() {
        let Walk { items, bytes, deepest } = walk;
        remember(list, Size { items, bytes, levels: deepest });
    }
    Ok(sum)
}

/// The words of minijinja.
fn cannot_add(a: &Value, b: &Value) -> Error {
    Error::new(
        ErrorKind::InvalidOperation,
        format!("tried to use + operator on unsupported types {} and {}", a.kind(), b.kind()),
    )
}

/// `a ~ b`
fn concat(state: &State, a: &Value, b: &Value) -> Result<String, Error> {
    let mut text = budget::Text::new(state);
    for value in [a, b] {
        match value.as_str() {
            Some(s) => text.push(s)?,
            None => text.print(format_args!("{value}"))?,
        }
    }
    Ok(text.into_string())
}

fn string(state: &State, value: &Value) -> Result<Value, Error> {
    if value.as_object().is_none() {
        return minijinja::filters::string(state, value);
    }
    let mut text = budget::Text::new(state);
    text.print(format_args!("{value}"))?;
    Ok(Value::from(text.into_string()))
}

fn pprint(state: &State, value: &Value) -> Result<Value, Error> {
    let mut text = budget::Text::new(state);
    text.print(format_args!("{value:#?}"))?;
    Ok(Value::from(text.into_string()))
}

pub fn add_to(env: &mut Environment) {
    env.add_filter(MEASURE, measure);
    env.add_filter(STORE, store);
    env.add_filter(CONCAT, concat);
    env.add_test(LOOK, look);
    env.add_test(CLOCK, clock);
    // In a list of one, which UnpackList opens again. minijinja takes half a step per item for a
    // plain list that a filter returns, and nothing for its own views; `look` and `add` take one
    // step per 64 items, and a list that grows in a loop needs that.
    env.add_filter(ADD, |state: &State, a: &Value, b: &Value| add(state, a, b).map(|v| vec![v]));
    env.add_filter(SLICED, |state: &State, v: Value| measure(state, v).map(|v| vec![v]));
    env.add_test(IS_OBJECT, |value: &Value| value.as_object().is_some());
    env.add_filter("string", string);
    env.add_filter("pprint", pprint);
    // The tests that compare.
    fn with_clock(
        env: &mut Environment,
        names: &[&'static str],
        test: fn(&State, &Value, &Value) -> Result<bool, Error>,
    ) {
        for name in names {
            env.add_test(*name, move |state: &State, a: &Value, b: &Value| {
                clock(b)?;
                test(state, a, b)
            });
        }
    }
    with_clock(env, &["eq", "equalto", "=="], |_, a, b| Ok(a == b));
    with_clock(env, &["ne", "!="], |_, a, b| Ok(a != b));
    with_clock(env, &["lt", "lessthan", "<"], |_, a, b| Ok(a < b));
    with_clock(env, &["le", "<="], |_, a, b| Ok(a <= b));
    with_clock(env, &["gt", "greaterthan", ">"], |_, a, b| Ok(a > b));
    with_clock(env, &["ge", ">="], |_, a, b| Ok(a >= b));
    with_clock(env, &["in"], minijinja::tests::is_in);
}

/// What is added around an instruction.
#[derive(Clone, Copy, PartialEq)]
enum Check {
    None,
    /// Before it: check the clock if the top of the stack is a list or dict.
    Clock,
    /// After it: look at the result.
    Look,
    /// After it: make the result plain and measure it.
    Measure,
    /// After it: the same for a slice.
    Sliced,
    /// Before it: check the value and the namespace.
    Store,
    /// Before it: `add` instead, when the right side is a list or dict.
    Add,
    /// Instead of it: `~` with the limits.
    Concat,
    /// Instead of it: template text goes through the formatter, which counts it.
    RawText,
}

impl Check {
    fn before(self) -> u32 {
        match self {
            Check::Clock => 3,
            Check::Store => 2,
            Check::Add => 6,
            Check::RawText => 1,
            _ => 0,
        }
    }

    fn after(self) -> u32 {
        match self {
            Check::Look => 3,
            Check::Measure => 1,
            Check::Sliced => 2,
            _ => 0,
        }
    }
}

/// Is the value on top of the stack, after the instruction at `at`, surely no list or dict?
/// `checks` holds the results for the instructions so far.
fn gives_scalar(code: &Instructions, checks: &[Check], at: u32) -> bool {
    match code.get(at) {
        Some(Instruction::LoadConst(value)) => value.as_object().is_none(),
        Some(Instruction::Add) => checks[at as usize] == Check::None,
        _ => false,
    }
}

/// `+` with a string or number on one side gives no list. Knows the common forms: `x + 'a'` and
/// `'a' + x.y.z`.
fn adds_scalar(code: &Instructions, checks: &[Check], targets: &[bool], at: u32) -> bool {
    use Instruction as I;
    let mut i = at;
    // Walks back over the right side; nothing may jump into the middle.
    while i > 0 && !targets[i as usize] {
        i -= 1;
        if gives_scalar(code, checks, i) {
            return true;
        }
        match code.get(i) {
            Some(I::GetAttr(_)) => {}
            Some(I::Lookup(_)) if i > 0 && !targets[i as usize] => {
                return gives_scalar(code, checks, i - 1);
            }
            _ => return false,
        }
    }
    false
}

fn check_for(code: &Instructions, checks: &[Check], targets: &[bool], at: u32) -> Check {
    use Instruction as I;
    let Some(instruction) = code.get(at) else { return Check::None };
    // A comparison with a string or number ends at once.
    let constant_operand = at > 0 && !targets[at as usize] && gives_scalar(code, checks, at - 1);
    match instruction {
        I::Slice => Check::Sliced,
        I::Mul
        | I::ApplyFilter(..)
        | I::CallFunction(..)
        | I::CallMethod(..)
        | I::CallObject(_) => Check::Measure,
        I::BuildList(Some(0)) | I::BuildTuple(Some(0)) | I::BuildMap(0) => Check::None,
        I::BuildList(_) | I::BuildTuple(_) | I::BuildMap(_) => Check::Look,
        I::Add if adds_scalar(code, checks, targets, at) => Check::None,
        I::Add => Check::Add,
        I::Eq
        | I::Ne
        | I::Gt
        | I::Gte
        | I::Lt
        | I::Lte
        | I::In
        | I::GetItem
        | I::CompareAndPreserve(_)
            if !constant_operand =>
        {
            Check::Clock
        }
        I::SetAttr(_) => Check::Store,
        I::StringConcat => Check::Concat,
        I::EmitRaw(_) => Check::RawText,
        _ => Check::None,
    }
}

/// The same program with the checks.
pub fn instrument<'s>(code: &Instructions<'s>) -> Instructions<'s> {
    use Instruction as I;
    let count = (0..).take_while(|i| code.get(*i).is_some()).count() as u32;
    let mut targets = vec![false; count as usize + 1];
    for i in 0..count {
        if let Some(
            I::Iterate(to)
            | I::Jump(to)
            | I::JumpIfFalse(to)
            | I::JumpIfFalseOrPop(to)
            | I::JumpIfTrueOrPop(to)
            | I::BuildMacro(_, to, _),
        ) = code.get(i)
        {
            targets[*to as usize] = true;
        }
    }
    let mut checks = Vec::with_capacity(count as usize);
    for i in 0..count {
        checks.push(check_for(code, &checks, &targets, i));
    }
    // New place of every instruction; a jump goes to the checks before its target.
    let mut places = Vec::with_capacity(checks.len() + 1);
    let mut next = 0;
    for check in &checks {
        places.push(next);
        next += check.before() + 1 + check.after();
    }
    places.push(next);
    let place = |old: &u32| places[*old as usize];
    // minijinja remembers the first filters and tests of a program in 50 numbered slots each. The
    // checks take the last ones; when the template needs those itself, !0 means a lookup by name.
    let slots_free = (0..count).all(|i| match code.get(i) {
        Some(I::ApplyFilter(_, _, id) | I::PerformTest(_, _, id)) => {
            usize::from(*id) < MAX_LOCALS - 5
        }
        _ => true,
    });
    let slot = |n: u8| if slots_free { MAX_LOCALS as u8 - 1 - n } else { !0 };

    let mut out = Instructions::new(code.name(), code.source());
    for (i, check) in (0..count).zip(checks) {
        let Some(instruction) = code.get(i) else { break };
        let here = places[i as usize];
        let line = u16::try_from(code.get_line(i).unwrap_or(0)).unwrap_or(u16::MAX);
        let mut add = |instruction: I<'s>| {
            out.add_with_line(instruction, line);
        };
        let test = |name, slot| [I::DupTop, I::PerformTest(name, Some(1), slot), I::DiscardTop];
        match check {
            Check::Clock => test(CLOCK, slot(1)).into_iter().for_each(&mut add),
            Check::Add => {
                add(I::DupTop);
                add(I::PerformTest(IS_OBJECT, Some(1), slot(2)));
                add(I::JumpIfFalse(here + 6));
                add(I::ApplyFilter(ADD, Some(2), slot(3)));
                add(I::UnpackList(1));
                add(I::Jump(here + 7));
            }
            Check::Store => {
                add(I::ApplyFilter(STORE, Some(2), slot(1)));
                add(I::UnpackList(2));
            }
            _ => {}
        }
        if let I::EmitRaw(text) = instruction {
            add(I::LoadConst(Value::from(*text)));
        }
        add(match instruction {
            I::EmitRaw(_) => I::Emit,
            I::StringConcat => I::ApplyFilter(CONCAT, Some(2), slot(2)),
            I::Iterate(to) => I::Iterate(place(to)),
            I::Jump(to) => I::Jump(place(to)),
            I::JumpIfFalse(to) => I::JumpIfFalse(place(to)),
            I::JumpIfFalseOrPop(to) => I::JumpIfFalseOrPop(place(to)),
            I::JumpIfTrueOrPop(to) => I::JumpIfTrueOrPop(place(to)),
            I::BuildMacro(name, to, flags) => I::BuildMacro(name, place(to), *flags),
            other => other.clone(),
        });
        match check {
            Check::Look => test(LOOK, slot(0)).into_iter().for_each(&mut add),
            Check::Measure => add(I::ApplyFilter(MEASURE, Some(1), slot(0))),
            Check::Sliced => {
                add(I::ApplyFilter(SLICED, Some(1), slot(4)));
                add(I::UnpackList(1));
            }
            _ => {}
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::{plain_dict_type, Dict};
    use crate::chat::tests::{render, render_slowly, render_with};
    use crate::{ERR_LIMIT_STEPS, ERR_TEMPLATE};
    use minijinja::Value;

    #[test]
    fn a_dict_literal_has_the_plain_type() {
        let (env, context) = (minijinja::Environment::new(), ());
        let dict = env.compile_expression("{'a': b}").unwrap().eval(context).unwrap();
        assert_eq!(dict.as_object().unwrap().type_name(), plain_dict_type());
        assert!(plain_dict_type().contains("Value"), "{}", plain_dict_type());
    }

    /// The jumps of the program must still arrive at the right place, with every kind of check
    /// before, after and at the target.
    #[test]
    fn control_flow_is_unchanged() {
        for (source, want) in [
            ("{{ 'a' + ('b' if x else 'c') }}", "ac"),
            ("{{ [1] + ([2] if not x else 'c') }}", "[1, 2]"),
            ("{{ (x or [1]) + (x or [2]) }}|{{ x and [1] }}", "[1, 2]|"),
            ("{% for i in [1, 2, 3] if i != 2 %}{{ i }}{% else %}e{% endfor %}", "13"),
            ("{% for i in [] %}{{ i }}{% else %}e{% endfor %}", "e"),
            ("{% for i in range(9) %}{% if i == 2 %}{% continue %}{% endif %}{% if i > 3 %}\
              {% break %}{% endif %}{{ i }},{% endfor %}", "0,1,3,"),
            ("{% macro m(a, b=[1] + [2]) %}{{ a }}{{ b }}{{ caller() if caller }}{% endmacro %}\
              {{ m('x') }}{% call m('y', b=3) %}z{% endcall %}", "x[1, 2]y3z"),
            ("{{ 1 < 2 < 3 }}{{ 1 < 3 < 2 }}{{ 2 in [1, 2] }}{{ 3 not in [1] }}", "TrueFalseTrueTrue"),
            ("{% set ns = namespace(a=1) %}{% set ns.a = [ns.a, 2] %}{% set ns.b %}t{% endset %}\
              {{ ns.a }}{{ ns.b }}", "[1, 2]t"),
            ("{{ [1, 2][::-1] }}{{ 'x' ~ [1] ~ none ~ 1.0 }}", "[2, 1]x[1]None1.0"),
            ("{{ dict(a=1, b=2)|tojson }}{{ {'b': 1, 'a': 2}.items()|list }}", "{\"a\": 1, \"b\": 2}[('b', 1), ('a', 2)]"),
        ] {
            assert_eq!(render(source).unwrap_or_else(|e| e.message), want, "{source}");
        }
    }

    /// More than 50 filters: the lookup slots of minijinja are all taken by the template.
    #[test]
    fn works_without_free_lookup_slots() {
        let names = "abs attr batch bool capitalize count default dictsort escape first float \
                     format indent int items join last length lines list lower map max min \
                     pprint reject rejectattr replace reverse round safe select selectattr slice \
                     sort split string sum title tojson trim unique upper urlencode zip chain \
                     groupby d e lstrip wordcount xmlattr truncate wordwrap center";
        let unused: String = names.split_whitespace().map(|n| format!("{{{{ x|{n} }}}}")).collect();
        let source = format!(
            "{{% if false %}}{unused}{{% endif %}}{{{{ [1][:] + [2] }}}}\
                              {{{{ 'a' ~ 1 }}}}"
        );
        assert_eq!(render(&source).unwrap_or_else(|e| e.message), "[1, 2]a1");
    }

    #[test]
    fn a_large_request_raises_the_item_limit() {
        let list = |n: usize| format!("{{\"x\": [{}1]}}", "1, ".repeat(n));
        let copy = "{{ (x + [1])|length }}";
        assert_eq!(render_with(copy, &list(400_000)).unwrap_or_else(|e| e.message), "400002");
        let err = render_with("{{ (x + x + x + x)|length }}", &list(400_000)).unwrap_err();
        assert_eq!(err.code, ERR_LIMIT_STEPS);
        assert!(err.message.contains("items"), "{}", err.message);
    }

    #[test]
    fn plus() {
        for (source, want) in [
            (
                "{{ (1,) + (2,) }}{{ [1] + range(2) }}{{ [1] + [2] + [3] }}",
                "(1, 2)[1, 0, 1][1, 2, 3]",
            ),
            (
                "{% set a = [1] %}{% set b = a + [2] %}{{ a }}{{ b }}{{ 1 + 2 }}{{ 'a' + 'b' }}",
                "[1][1, 2]3ab",
            ),
            ("{% for x in [[1], 'b', 3] %}{{ x + x }}{% endfor %}", "[1, 1]bb6"),
        ] {
            assert_eq!(render(source).unwrap_or_else(|e| e.message), want, "{source}");
        }
        for (source, kinds) in [
            ("{{ [1] + (1,) }}", "sequence and sequence"),
            ("{{ none + [1] }}", "none and sequence"),
            ("{{ 'a' + [1] }}", "string and sequence"),
            ("{{ [1] + {} }}", "sequence and map"),
            ("{{ [1] + 'a' }}", "sequence and string"),
        ] {
            let err = render(source).unwrap_err();
            assert!(err.message.contains(&format!("unsupported types {kinds}")), "{}", err.message);
        }
    }

    /// Steps, unlike time, are the same on every machine.
    #[test]
    fn growing_and_slicing_take_few_steps() {
        for set in ["ns.l + [i]", "ns.l[1:] + [i, i]"] {
            let source = format!(
                "{{% set ns = namespace(l=[0]) %}}{{% for i in range(4000) %}}\
                 {{% set ns.l = {set} %}}{{% endfor %}}{{{{ ns.l|length }}}}"
            );
            assert_eq!(render_slowly(&source).unwrap_or_else(|e| e.message), "4001", "{set}");
        }
    }

    /// A remembered size counts like a new walk.
    #[test]
    fn limits_hold_for_remembered_lists() {
        let grow = |set: &str| {
            format!(
                "{{% set ns = namespace(l=range(100)|list) %}}{{% for i in range(300) %}}\
                 {{% set ns.l = {set} %}}{{% endfor %}}{{{{ ns.l|length }}}}"
            )
        };
        for (set, want) in [
            ("ns.l + ns.l", "items"),
            ("[ns.l, ns.l]", "items"),
            ("ns.l + ['x' * 100000]", "items"),
            ("ns.l + [[ns.l]]", "items"),
            ("range(40)|list + [ns.l]", "levels deep"),
        ] {
            let err = render(&grow(set)).unwrap_err();
            assert_eq!(err.code, ERR_LIMIT_STEPS, "{set}: {}", err.message);
            assert!(err.message.contains(want), "{set}: {}", err.message);
        }
        assert_eq!(render(&grow("ns.l + [i]")).unwrap_or_else(|e| e.message), "400");
        // Exactly the deepest list, through remembered ones.
        let nested = |n: usize| {
            let wrap = "{% set x = range(40)|list + [x] %}";
            format!("{{% set x = 1 %}}{}{{{{ x|length }}}}", wrap.repeat(n))
        };
        assert_eq!(render(&nested(200)).unwrap_or_else(|e| e.message), "41");
        assert!(render(&nested(201)).unwrap_err().message.contains("levels deep"));
    }

    #[test]
    fn what_a_list_cannot_hold() {
        for item in ["namespace()", "m", "range", "loop"] {
            let source = format!(
                "{{% macro m() %}}{{% endmacro %}}{{% for i in [1] %}}{{{{ [{item}] }}}}{{% endfor %}}"
            );
            let err = render(&source).unwrap_err();
            assert_eq!(err.code, ERR_TEMPLATE, "{item}: {}", err.message);
            assert!(err.message.contains("can only hold"), "{item}: {}", err.message);
        }
    }

    #[test]
    fn a_plain_copy_of_a_dict() {
        let pairs = vec![(Value::from("b"), Value::from(1)), (Value::from("a"), Value::from(2))];
        let index = pairs.iter().enumerate().map(|(i, (k, _))| (k.clone(), i)).collect();
        let dict = Value::from_object(Dict { index, pairs });
        assert_eq!(dict.to_string(), "{'b': 1, 'a': 2}");
        assert_eq!(dict.get_attr("a").unwrap(), Value::from(2));
        assert_eq!(dict.len(), Some(2));
    }
}
