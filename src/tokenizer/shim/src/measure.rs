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

use std::collections::BTreeMap;
use std::sync::{Arc, OnceLock};

use minijinja::machinery::{Instruction, Instructions};
use minijinja::value::{DynObject, Enumerator, Object, ObjectRepr, Tuple};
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

/// Counts what a value stands for.
struct Walk {
    items: u64,
    bytes: usize,
}

impl Walk {
    fn item(&mut self, value: &Value, depth: usize) -> Result<(), Error> {
        budget::tick()?;
        self.items += 1;
        if let Some(text) = value.as_str() {
            self.bytes += text.len();
        }
        if self.items + (self.bytes / BYTES_PER_ITEM) as u64 > budget::max_items() {
            return Err(budget::stop(Hit::Size));
        }
        let Some(object) = value.as_object() else { return Ok(()) };
        if !can_be_item(object) {
            return Err(not_an_item());
        }
        if depth >= MAX_DEPTH {
            return Err(budget::stop(Hit::Depth));
        }
        self.inside(object, depth + 1)
    }

    fn inside(&mut self, object: &DynObject, depth: usize) -> Result<(), Error> {
        if let Some(items) = object.downcast_ref::<Vec<Value>>() {
            return items.iter().try_for_each(|item| self.item(item, depth));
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
        let mut walk = Walk { items: 0, bytes: 0 };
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
    /// Before it: check the value and the namespace.
    Store,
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
            Check::RawText => 1,
            _ => 0,
        }
    }

    fn after(self) -> u32 {
        match self {
            Check::Look => 3,
            Check::Measure => 1,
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
        I::Slice
        | I::Mul
        | I::ApplyFilter(..)
        | I::CallFunction(..)
        | I::CallMethod(..)
        | I::CallObject(_) => Check::Measure,
        I::BuildList(Some(0)) | I::BuildTuple(Some(0)) | I::BuildMap(0) => Check::None,
        I::BuildList(_) | I::BuildTuple(_) | I::BuildMap(_) => Check::Look,
        I::Add if adds_scalar(code, checks, targets, at) => Check::None,
        I::Add => Check::Look,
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
            usize::from(*id) < MAX_LOCALS - 3
        }
        _ => true,
    });
    let slot = |n: u8| if slots_free { MAX_LOCALS as u8 - 1 - n } else { !0 };

    let mut out = Instructions::new(code.name(), code.source());
    for (i, check) in (0..count).zip(checks) {
        let Some(instruction) = code.get(i) else { break };
        let line = u16::try_from(code.get_line(i).unwrap_or(0)).unwrap_or(u16::MAX);
        let mut add = |instruction: I<'s>| {
            out.add_with_line(instruction, line);
        };
        let test = |name, slot| [I::DupTop, I::PerformTest(name, Some(1), slot), I::DiscardTop];
        match check {
            Check::Clock => test(CLOCK, slot(1)).into_iter().for_each(&mut add),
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
            _ => {}
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::{plain_dict_type, Dict};
    use crate::chat::tests::{render, render_with};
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
