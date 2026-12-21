//! Custom WGSL shaders drawn over instanced rectangles.
//!
//! A [`CustomShader`] is a WGSL fragment function that GPUI runs over a batch
//! of rectangles, one GPU instance each. GPUI supplies the vertex stage, the
//! clipping to the element's content mask, the element opacity and the blend
//! mode; the shader only decides each pixel's color from the instance's data.
//!
//! The shader source must declare:
//!
//! ```wgsl
//! struct InstanceData {
//!     // Fields matching the Rust instance type, in order and layout.
//! }
//!
//! fn shade(input: ShaderInput, data: InstanceData) -> vec4<f32> {
//!     // Return a straight-alpha color with sRGB components, like `gpui::Rgba`.
//! }
//! ```
//!
//! `ShaderInput` gives the fragment's position relative to the instance's
//! origin and the instance's size, both in device pixels, and the window's
//! scale factor. GPUI blends colors as their sRGB components, the way
//! [`crate::Rgba`] stores them, so an `Rgba` sent as `vec4<f32>` can be
//! returned as is; `gpui_hsla_to_rgba` converts an [`crate::Hsla`] sent as
//! `vec4<f32>(h, s, l, a)`.
//!
//! The Rust instance type must have the same layout as `InstanceData` under
//! WGSL's storage buffer rules. Using only `f32`, `u32`, `i32` and arrays or
//! `vec4`s of them, with `vec2`/`vec4` fields at 8/16 byte aligned offsets, is
//! the simplest way to keep them equal. Renderers check that the sizes agree
//! before drawing and skip the shader, logging an error, if they don't.
//!
//! Every backend compiles the same WGSL module: wgpu directly, Metal and
//! Direct3D 11 after translating it with Naga.

use std::{
    borrow::Cow,
    fmt,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
};

use crate::{Bounds, ContentMask, ScaledPixels};

/// Identifies a [`CustomShader`] for the lifetime of the process, so that
/// renderers can cache its compiled pipeline.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct CustomShaderId(pub u64);

/// Bytes of the per-instance header GPUI writes before each instance's data:
/// its bounds, its content mask, and its scale factor and opacity.
pub const CUSTOM_SHADER_HEADER_SIZE: usize = 48;

/// The vertex entry point of a custom shader module.
pub const CUSTOM_SHADER_VERTEX_ENTRY: &str = "gpui_custom_vs";
/// The fragment entry point of a custom shader module.
pub const CUSTOM_SHADER_FRAGMENT_ENTRY: &str = "gpui_custom_fs";

/// A WGSL shader GPUI draws over instanced rectangles. See the module docs.
///
/// Create it once, for example in a `static` with `LazyLock`, and paint it
/// with [`crate::Window::paint_shader`]. Each `CustomShader` compiles to its
/// own pipeline, so creating one per frame would compile it every frame.
pub struct CustomShader<T> {
    erased: ErasedCustomShader,
    _instance: std::marker::PhantomData<fn(T)>,
}

impl<T> Clone for CustomShader<T> {
    fn clone(&self) -> Self {
        Self {
            erased: self.erased.clone(),
            _instance: std::marker::PhantomData,
        }
    }
}

impl<T> fmt::Debug for CustomShader<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.erased.fmt(f)
    }
}

impl<T: bytemuck::NoUninit> CustomShader<T> {
    /// Creates a shader from WGSL source that defines `InstanceData` and
    /// `shade`, with instances of type `T`.
    pub fn new(label: &'static str, source: impl Into<Cow<'static, str>>) -> Self {
        static NEXT_ID: AtomicU64 = AtomicU64::new(0);
        assert!(
            std::mem::size_of::<T>() > 0,
            "custom shader instance data can't be zero-sized, because WGSL structs can't be empty"
        );
        Self {
            erased: ErasedCustomShader(Arc::new(CustomShaderInner {
                id: CustomShaderId(NEXT_ID.fetch_add(1, Ordering::Relaxed)),
                label,
                source: source.into(),
                data_size: std::mem::size_of::<T>(),
            })),
            _instance: std::marker::PhantomData,
        }
    }
}

impl<T> CustomShader<T> {
    /// The shader without its instance type, as the scene stores it.
    pub fn erased(&self) -> &ErasedCustomShader {
        &self.erased
    }
}

struct CustomShaderInner {
    id: CustomShaderId,
    label: &'static str,
    source: Cow<'static, str>,
    data_size: usize,
}

/// A [`CustomShader`] without its instance type.
#[derive(Clone)]
pub struct ErasedCustomShader(Arc<CustomShaderInner>);

impl fmt::Debug for ErasedCustomShader {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CustomShader")
            .field("id", &self.0.id)
            .field("label", &self.0.label)
            .finish()
    }
}

impl ErasedCustomShader {
    /// The shader's id, unique for the lifetime of the process.
    pub fn id(&self) -> CustomShaderId {
        self.0.id
    }

    /// The label given when the shader was created.
    pub fn label(&self) -> &'static str {
        self.0.label
    }

    /// The size of the Rust instance type, which `InstanceData` must match.
    pub fn data_size(&self) -> usize {
        self.0.data_size
    }

    /// The size of one instance in the instance buffer: the header and the
    /// data, padded to the 16 byte alignment of the WGSL instance struct.
    pub fn instance_stride(&self) -> usize {
        CUSTOM_SHADER_HEADER_SIZE + self.0.data_size.next_multiple_of(16)
    }

    /// The user's WGSL source, as given.
    pub fn source(&self) -> &str {
        &self.0.source
    }

    /// The complete WGSL module every backend compiles: GPUI's prelude, the
    /// user's source and GPUI's entry points.
    ///
    /// The module reads `GlobalParams` from a uniform at group 0, binding 0
    /// and the instances from a read-only storage buffer at group 1, binding 0.
    pub fn wgsl_module(&self) -> String {
        format!(
            "{CUSTOM_SHADER_PRELUDE}\n// --- {} --- //\n{}\n{CUSTOM_SHADER_ENTRY_POINTS}",
            self.0.label, self.0.source
        )
    }
}

/// Uniforms the renderer binds at group 0, binding 0 of a custom shader. It
/// is a prefix-compatible view of the wgpu renderer's global parameters.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct CustomShaderGlobals {
    /// The render target's size in device pixels.
    pub viewport_size: [f32; 2],
    /// Unused by custom shaders.
    pub pad0: [u32; 4],
    /// Non-zero when the target expects premultiplied alpha.
    pub premultiplied_alpha: u32,
    /// Unused by custom shaders.
    pub pad1: u32,
}

const CUSTOM_SHADER_PRELUDE: &str = r#"
struct GpuiCustomGlobals {
    viewport_size: vec2<f32>,
    pad0: u32,
    pad1: u32,
    pad2: u32,
    pad3: u32,
    premultiplied_alpha: u32,
    pad4: u32,
}

@group(0) @binding(0) var<uniform> gpui_globals: GpuiCustomGlobals;

/// What GPUI tells `shade` about the fragment it colors.
struct ShaderInput {
    /// The fragment's center relative to the instance's origin, in device pixels.
    position: vec2<f32>,
    /// The instance's size in device pixels.
    size: vec2<f32>,
    /// Device pixels per logical pixel.
    scale_factor: f32,
}

/// Converts a `gpui::Hsla` sent as `vec4(h, s, l, a)` to RGBA, like `gpui::Rgba`.
fn gpui_hsla_to_rgba(hsla: vec4<f32>) -> vec4<f32> {
    let h = hsla.x * 6.0;
    let s = hsla.y;
    let l = hsla.z;
    let a = hsla.w;

    let c = (1.0 - abs(2.0 * l - 1.0)) * s;
    let x = c * (1.0 - abs(h % 2.0 - 1.0));
    let m = l - c / 2.0;
    var color = vec3<f32>(m);

    if (h >= 0.0 && h < 1.0) {
        color.r += c;
        color.g += x;
    } else if (h >= 1.0 && h < 2.0) {
        color.r += x;
        color.g += c;
    } else if (h >= 2.0 && h < 3.0) {
        color.g += c;
        color.b += x;
    } else if (h >= 3.0 && h < 4.0) {
        color.g += x;
        color.b += c;
    } else if (h >= 4.0 && h < 5.0) {
        color.r += x;
        color.b += c;
    } else {
        color.r += c;
        color.b += x;
    }

    return vec4<f32>(color, a);
}
"#;

const CUSTOM_SHADER_ENTRY_POINTS: &str = r#"
// --- gpui entry points --- //

struct GpuiCustomInstance {
    // origin.xy, size.zw in device pixels
    bounds: vec4<f32>,
    // origin.xy, size.zw in device pixels
    content_mask: vec4<f32>,
    // x: scale factor, y: opacity
    params: vec4<f32>,
    data: InstanceData,
}

@group(1) @binding(0) var<storage, read> gpui_instances: array<GpuiCustomInstance>;

struct GpuiCustomVarying {
    @builtin(position) position: vec4<f32>,
    @location(0) @interpolate(flat) instance_id: u32,
}

@vertex
fn gpui_custom_vs(
    @builtin(vertex_index) vertex_id: u32,
    @builtin(instance_index) instance_id: u32,
) -> GpuiCustomVarying {
    let unit_vertex = vec2<f32>(f32(vertex_id & 1u), 0.5 * f32(vertex_id & 2u));
    let instance = gpui_instances[instance_id];
    let origin = max(instance.bounds.xy, instance.content_mask.xy);
    let corner = min(
        instance.bounds.xy + instance.bounds.zw,
        instance.content_mask.xy + instance.content_mask.zw,
    );
    let position = origin + unit_vertex * max(corner - origin, vec2<f32>(0.0));
    let device_position =
        position / gpui_globals.viewport_size * vec2<f32>(2.0, -2.0) + vec2<f32>(-1.0, 1.0);

    var out: GpuiCustomVarying;
    out.position = vec4<f32>(device_position, 0.0, 1.0);
    out.instance_id = instance_id;
    return out;
}

@fragment
fn gpui_custom_fs(input: GpuiCustomVarying) -> @location(0) vec4<f32> {
    let instance = gpui_instances[input.instance_id];
    var shader_input: ShaderInput;
    shader_input.position = input.position.xy - instance.bounds.xy;
    shader_input.size = instance.bounds.zw;
    shader_input.scale_factor = instance.params.x;
    let color = shade(shader_input, instance.data);
    let alpha = color.a * instance.params.y;
    let multiplier = select(1.0, alpha, gpui_globals.premultiplied_alpha != 0u);
    return vec4<f32>(color.rgb * multiplier, alpha);
}
"#;

/// Checks that a custom shader's module parses and validates, and that its
/// `InstanceData` has the size of the Rust instance type. Renderers call this
/// before compiling the module for their backend.
pub fn validate_custom_shader(
    shader: &ErasedCustomShader,
) -> anyhow::Result<(naga::Module, naga::valid::ModuleInfo)> {
    let source = shader.wgsl_module();
    let module = naga::front::wgsl::parse_str(&source).map_err(|error| {
        anyhow::anyhow!(
            "parsing custom shader {:?}:\n{}",
            shader.label(),
            error.emit_to_string(&source)
        )
    })?;
    let info = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::empty(),
    )
    .validate(&module)
    .map_err(|error| {
        anyhow::anyhow!(
            "validating custom shader {:?}:\n{}",
            shader.label(),
            error.emit_to_string(&source)
        )
    })?;

    let data_type = module
        .types
        .iter()
        .find(|(_, ty)| ty.name.as_deref() == Some("InstanceData"))
        .map(|(handle, _)| handle)
        .ok_or_else(|| {
            anyhow::anyhow!(
                "custom shader {:?} has no InstanceData struct",
                shader.label()
            )
        })?;
    let mut layouter = naga::proc::Layouter::default();
    layouter.update(module.to_ctx()).map_err(|error| {
        anyhow::anyhow!("laying out custom shader {:?}: {error}", shader.label())
    })?;
    let wgsl_size = layouter[data_type].size as usize;
    anyhow::ensure!(
        wgsl_size == shader.data_size(),
        "custom shader {:?}: InstanceData is {wgsl_size} bytes in WGSL but the Rust instance type is {} bytes",
        shader.label(),
        shader.data_size(),
    );
    Ok((module, info))
}

impl crate::PaintShader {
    /// Builds a primitive from instances in device pixels. Instances that are
    /// empty or entirely outside the content mask are left out, and `None` is
    /// returned when none are left.
    pub fn new<T: bytemuck::NoUninit>(
        shader: &CustomShader<T>,
        instances: impl IntoIterator<Item = (Bounds<ScaledPixels>, T)>,
        content_mask: ContentMask<ScaledPixels>,
        scale_factor: f32,
        opacity: f32,
    ) -> Option<Self> {
        let shader = shader.erased();
        let stride = shader.instance_stride();
        let mut bytes = Vec::new();
        let mut union: Option<Bounds<ScaledPixels>> = None;
        for (bounds, data) in instances {
            if bounds.is_empty() || !bounds.intersects(&content_mask.bounds) {
                continue;
            }
            union = Some(union.map_or(bounds, |union| union.union(&bounds)));
            push_instance(
                &mut bytes,
                stride,
                bounds,
                &content_mask,
                scale_factor,
                opacity,
                bytemuck::bytes_of(&data),
            );
        }
        Some(Self {
            order: 0,
            bounds: union?,
            content_mask,
            shader: shader.clone(),
            instances: bytes.into(),
        })
    }
}

/// Appends one instance, its header followed by its data, to a custom shader
/// primitive's instance bytes.
fn push_instance(
    bytes: &mut Vec<u8>,
    stride: usize,
    bounds: Bounds<ScaledPixels>,
    content_mask: &ContentMask<ScaledPixels>,
    scale_factor: f32,
    opacity: f32,
    data: &[u8],
) {
    let start = bytes.len();
    let header: [f32; 12] = [
        bounds.origin.x.0,
        bounds.origin.y.0,
        bounds.size.width.0,
        bounds.size.height.0,
        content_mask.bounds.origin.x.0,
        content_mask.bounds.origin.y.0,
        content_mask.bounds.size.width.0,
        content_mask.bounds.size.height.0,
        scale_factor,
        opacity,
        0.0,
        0.0,
    ];
    bytes.extend_from_slice(bytemuck::cast_slice(&header));
    bytes.extend_from_slice(data);
    bytes.resize(start + stride, 0);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[repr(C)]
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    struct NoteData {
        color: [f32; 4],
        border_color: [f32; 4],
        border_width: f32,
        pad: [f32; 3],
    }

    const NOTE_SHADER: &str = r#"
struct InstanceData {
    color: vec4<f32>,
    border_color: vec4<f32>,
    border_width: f32,
}

fn shade(input: ShaderInput, data: InstanceData) -> vec4<f32> {
    let border = data.border_width * input.scale_factor;
    let inside = all(input.position >= vec2<f32>(border))
        && all(input.position < input.size - vec2<f32>(border));
    return gpui_hsla_to_rgba(select(data.border_color, data.color, inside));
}
"#;

    #[test]
    fn validates_a_matching_shader() {
        let shader = CustomShader::<NoteData>::new("notes", NOTE_SHADER);
        validate_custom_shader(shader.erased()).unwrap();
        assert_eq!(shader.erased().instance_stride(), 48 + 48);
    }

    #[test]
    fn rejects_mismatched_instance_size() {
        let shader = CustomShader::<[f32; 4]>::new("notes", NOTE_SHADER);
        let error = validate_custom_shader(shader.erased()).unwrap_err();
        assert!(
            error.to_string().contains("InstanceData is 48 bytes"),
            "{error}"
        );
    }

    #[test]
    fn reports_wgsl_errors() {
        let shader = CustomShader::<[f32; 4]>::new("broken", "fn shade() {}");
        assert!(validate_custom_shader(shader.erased()).is_err());
    }

    #[test]
    fn distinct_shaders_have_distinct_ids() {
        let a = CustomShader::<[f32; 4]>::new("a", "");
        let b = CustomShader::<[f32; 4]>::new("b", "");
        assert_ne!(a.erased().id(), b.erased().id());
        assert_eq!(a.clone().erased().id(), a.erased().id());
    }
}
