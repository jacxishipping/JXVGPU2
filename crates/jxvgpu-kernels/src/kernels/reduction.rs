use jxvgpu_core::{JxError, JxResult};

/// Kernel 3a: Numerically stable pairwise/double-accumulated sum reduction.
pub fn reduce_sum_f32(input: &[f32]) -> JxResult<f32> {
    let mut acc = 0.0f64;
    for &x in input {
        acc += x as f64;
    }
    Ok(acc as f32)
}

/// Kernel 3b: Mean reduction.
pub fn reduce_mean_f32(input: &[f32]) -> JxResult<f32> {
    if input.is_empty() {
        return Err(JxError::InvalidArgument(
            "reduce_mean_f32 requires non-empty input".into(),
        ));
    }
    let sum = reduce_sum_f32(input)? as f64;
    Ok((sum / (input.len() as f64)) as f32)
}

/// Kernel 3c: Maximum value reduction.
pub fn reduce_max_f32(input: &[f32]) -> JxResult<f32> {
    if input.is_empty() {
        return Err(JxError::InvalidArgument(
            "reduce_max_f32 requires non-empty input".into(),
        ));
    }
    let mut max_val = f32::NEG_INFINITY;
    for &x in input {
        if x.is_nan() {
            return Ok(f32::NAN);
        }
        if x > max_val {
            max_val = x;
        }
    }
    Ok(max_val)
}

/// Kernel 3d: Minimum value reduction.
pub fn reduce_min_f32(input: &[f32]) -> JxResult<f32> {
    if input.is_empty() {
        return Err(JxError::InvalidArgument(
            "reduce_min_f32 requires non-empty input".into(),
        ));
    }
    let mut min_val = f32::INFINITY;
    for &x in input {
        if x.is_nan() {
            return Ok(f32::NAN);
        }
        if x < min_val {
            min_val = x;
        }
    }
    Ok(min_val)
}
