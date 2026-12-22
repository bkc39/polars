use polars_core::prelude::*;
use polars_core::series::ops::NullBehavior;

pub fn diff(s: &Series, n: i64, null_behavior: NullBehavior) -> PolarsResult<Series> {
    use DataType::*;
    let s = match s.dtype() {
        UInt8 => s.cast(&Int16)?,
        UInt16 => s.cast(&Int32)?,
        UInt32 | UInt64 => s.cast(&Int64)?,
        _ => s.clone(),
    };

    match null_behavior {
        NullBehavior::Ignore => &s - &s.shift(n),
        NullBehavior::Drop => {
            // A shift past the end drops every element.
            let dropped = usize::try_from(n.unsigned_abs()).map_or(s.len(), |n| n.min(s.len()));
            let len = s.len() - dropped;
            let (start, end) = (s.slice(0, len), s.slice(dropped as i64, len));
            if n < 0 { &start - &end } else { &end - &start }
        },
    }
}
