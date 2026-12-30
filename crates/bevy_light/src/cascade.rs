//! Provides shadow cascade configuration and construction helpers.

use bevy_camera::{Camera, Projection};
use bevy_ecs::{entity::EntityHashMap, prelude::*};
use bevy_math::{ops, Mat4, Vec3, Vec3A, Vec4};
use bevy_reflect::prelude::*;
use bevy_transform::components::GlobalTransform;

use crate::{DirectionalLight, DirectionalLightShadowMap};

/// Controls how cascaded shadow mapping works.
/// Prefer using [`CascadeShadowConfigBuilder`] to construct an instance.
///
/// ```
/// # use bevy_light::CascadeShadowConfig;
/// # use bevy_light::CascadeShadowConfigBuilder;
/// # use bevy_utils::default;
/// #
/// let config: CascadeShadowConfig = CascadeShadowConfigBuilder {
///   maximum_distance: 100.0,
///   ..default()
/// }.into();
/// ```
#[derive(Component, Clone, Debug, Reflect)]
#[reflect(Component, Default, Debug, Clone)]
pub struct CascadeShadowConfig {
    /// The (positive) distance to the far boundary of each cascade.
    pub bounds: Vec<f32>,
    /// The proportion of overlap each cascade has with the previous cascade.
    pub overlap_proportion: f32,
    /// The (positive) distance to the near boundary of the first cascade.
    pub minimum_distance: f32,
}

impl Default for CascadeShadowConfig {
    fn default() -> Self {
        CascadeShadowConfigBuilder::default().into()
    }
}

fn calculate_cascade_bounds(
    num_cascades: usize,
    nearest_bound: f32,
    shadow_maximum_distance: f32,
) -> Vec<f32> {
    if num_cascades == 1 {
        return vec![shadow_maximum_distance];
    }
    let base = ops::powf(
        shadow_maximum_distance / nearest_bound,
        1.0 / (num_cascades - 1) as f32,
    );
    (0..num_cascades)
        .map(|i| nearest_bound * ops::powf(base, i as f32))
        .collect()
}

/// Builder for [`CascadeShadowConfig`].
#[derive(Clone)]
pub struct CascadeShadowConfigBuilder {
    /// The number of shadow cascades.
    /// More cascades increases shadow quality by mitigating perspective aliasing - a phenomenon where areas
    /// nearer the camera are covered by fewer shadow map texels than areas further from the camera, causing
    /// blocky looking shadows.
    ///
    /// This does come at the cost increased rendering overhead, however this overhead is still less
    /// than if you were to use fewer cascades and much larger shadow map textures to achieve the
    /// same quality level.
    ///
    /// In case rendered geometry covers a relatively narrow and static depth relative to camera, it may
    /// make more sense to use fewer cascades and a higher resolution shadow map texture as perspective aliasing
    /// is not as much an issue. Be sure to adjust `minimum_distance` and `maximum_distance` appropriately.
    pub num_cascades: usize,
    /// The minimum shadow distance, which can help improve the texel resolution of the first cascade.
    /// Areas nearer to the camera than this will likely receive no shadows.
    ///
    /// NOTE: Due to implementation details, this usually does not impact shadow quality as much as
    /// `first_cascade_far_bound` and `maximum_distance`. At many view frustum field-of-views, the
    /// texel resolution of the first cascade is dominated by the width / height of the view frustum plane
    /// at `first_cascade_far_bound` rather than the depth of the frustum from `minimum_distance` to
    /// `first_cascade_far_bound`.
    pub minimum_distance: f32,
    /// The maximum shadow distance.
    /// Areas further from the camera than this will likely receive no shadows.
    pub maximum_distance: f32,
    /// Sets the far bound of the first cascade, relative to the view origin.
    /// In-between cascades will be exponentially spaced relative to the maximum shadow distance.
    /// NOTE: This is ignored if there is only one cascade, the maximum distance takes precedence.
    pub first_cascade_far_bound: f32,
    /// Sets the overlap proportion between cascades.
    /// The overlap is used to make the transition from one cascade's shadow map to the next
    /// less abrupt by blending between both shadow maps.
    pub overlap_proportion: f32,
}

impl CascadeShadowConfigBuilder {
    /// Returns the cascade config as specified by this builder.
    pub fn build(&self) -> CascadeShadowConfig {
        assert!(
            self.num_cascades > 0,
            "num_cascades must be positive, but was {}",
            self.num_cascades
        );
        assert!(
            self.minimum_distance >= 0.0,
            "maximum_distance must be non-negative, but was {}",
            self.minimum_distance
        );
        assert!(
            self.num_cascades == 1 || self.minimum_distance < self.first_cascade_far_bound,
            "minimum_distance must be less than first_cascade_far_bound, but was {}",
            self.minimum_distance
        );
        assert!(
            self.maximum_distance > self.minimum_distance,
            "maximum_distance must be greater than minimum_distance, but was {}",
            self.maximum_distance
        );
        assert!(
            (0.0..1.0).contains(&self.overlap_proportion),
            "overlap_proportion must be in [0.0, 1.0) but was {}",
            self.overlap_proportion
        );
        CascadeShadowConfig {
            bounds: calculate_cascade_bounds(
                self.num_cascades,
                self.first_cascade_far_bound,
                self.maximum_distance,
            ),
            overlap_proportion: self.overlap_proportion,
            minimum_distance: self.minimum_distance,
        }
    }
}

impl Default for CascadeShadowConfigBuilder {
    fn default() -> Self {
        // The defaults are chosen to be similar to be Unity, Unreal, and Godot.
        // Unity: first cascade far bound = 10.05, maximum distance = 150.0
        // Unreal Engine 5: maximum distance = 200.0
        // Godot: first cascade far bound = 10.0, maximum distance = 100.0
        Self {
            // Currently only support one cascade in WebGL 2.
            num_cascades: if cfg!(all(
                feature = "webgl",
                target_arch = "wasm32",
                not(feature = "webgpu")
            )) {
                1
            } else {
                4
            },
            minimum_distance: 0.1,
            maximum_distance: 150.0,
            first_cascade_far_bound: 10.0,
            overlap_proportion: 0.2,
        }
    }
}

impl From<CascadeShadowConfigBuilder> for CascadeShadowConfig {
    fn from(builder: CascadeShadowConfigBuilder) -> Self {
        builder.build()
    }
}

/// Draws the last cascade of a [`DirectionalLight`](crate::DirectionalLight)
/// from a fixed region of the world and refreshes it over several frames.
///
/// The cascade covers the sphere at `center` with `radius` instead of
/// following the camera, so its projection only changes when the light turns
/// or the region changes. Each frame draws a different `1 / refresh_frames`
/// share of the casters into a separate texture. The renderer samples the
/// last completed map until the next one is ready. Static shadows stay exact;
/// shadows of moving casters in this cascade update every `refresh_frames`
/// frames. Use it when the whole scene fits within the region, for example a
/// bounded level.
#[derive(Component, Clone, Debug, Reflect)]
#[reflect(Component, Debug, Clone)]
pub struct FixedFarCascade {
    /// The centre of the region in world space.
    pub center: Vec3,
    /// The radius of the region in world units.
    pub radius: f32,
    /// The number of frames over which the casters are drawn.
    pub refresh_frames: u32,
    #[reflect(ignore, clone)]
    state: EntityHashMap<FixedFarState>,
}

impl FixedFarCascade {
    /// Covers the sphere at `center` and redraws it over `refresh_frames` frames.
    pub fn new(center: Vec3, radius: f32, refresh_frames: u32) -> Self {
        Self {
            center,
            radius,
            refresh_frames,
            state: EntityHashMap::default(),
        }
    }

    /// This frame's work on the cascade of `view`, if it has one.
    pub fn frame(&self, view: Entity) -> Option<FixedFarFrame> {
        self.state.get(&view).and_then(FixedFarState::frame)
    }
}

#[derive(Clone, Debug, Default)]
struct FixedFarState {
    /// The cascade being drawn.
    build: Option<Cascade>,
    /// The last completed cascade.
    front: Option<Cascade>,
    phase: u32,
    slices: u32,
    complete: bool,
}

impl FixedFarState {
    fn frame(&self) -> Option<FixedFarFrame> {
        let build = self.build.as_ref()?;
        let sampled = if self.complete {
            build
        } else {
            self.front.as_ref()?
        };
        Some(FixedFarFrame {
            phase: self.phase,
            slices: self.slices,
            clear: self.phase == 0,
            complete: self.complete,
            sampled: sampled.clone(),
        })
    }

    /// Moves to the next share. A new projection, such as from a turning
    /// light, is taken only when a map starts, so every map completes and
    /// each one is at most `refresh_frames` frames old.
    fn advance(&mut self, current: Cascade, refresh_frames: u32) {
        if self.complete {
            self.front = self.build.take();
            self.complete = false;
        } else if self.build.is_some() {
            self.phase += 1;
        }
        if self.build.is_none() {
            self.build = Some(current);
            self.phase = 0;
        }
        // Without a completed map, draw every caster at once.
        self.slices = if self.front.is_some() {
            refresh_frames.max(1)
        } else {
            1
        };
        self.phase = self.phase.min(self.slices - 1);
        self.complete = self.phase + 1 >= self.slices;
    }
}

/// The part of a [`FixedFarCascade`] drawn this frame.
#[derive(Clone, Debug)]
pub struct FixedFarFrame {
    /// Which share of the casters is drawn.
    pub phase: u32,
    /// The number of shares.
    pub slices: u32,
    /// Whether this frame starts a new map.
    pub clear: bool,
    /// Whether the map is complete after this frame.
    pub complete: bool,
    /// The cascade to sample this frame.
    pub sampled: Cascade,
}

impl FixedFarFrame {
    /// Whether `entity` is drawn into the map this frame.
    pub fn draws(&self, entity: Entity) -> bool {
        self.slices <= 1 || entity.index_u32() % self.slices == self.phase
    }
}

/// A [`DirectionalLight`]'s per-view list of [`Cascade`]s.
#[derive(Component, Clone, Debug, Default, Reflect)]
#[reflect(Component, Debug, Default, Clone)]
pub struct Cascades {
    /// Map from a view to the configuration of each of its [`Cascade`]s.
    pub cascades: EntityHashMap<Vec<Cascade>>,
}

/// A single cascade of a view's shadow map cascade. Several of these are
/// used to cover most of the view to ensure most geometry gets shadows, with
/// some overlap for blending at cascade transitions. Farther away cascades
/// are larger and have a lower effective shadowmap texel per world unit
/// resolution. All cascades have the same pixel dimensions however.
#[derive(Clone, Debug, Default, Reflect)]
#[reflect(Clone, Default)]
pub struct Cascade {
    /// The transform of the light, i.e. the view to world matrix.
    pub world_from_cascade: Mat4,
    /// The orthographic projection for this cascade.
    pub clip_from_cascade: Mat4,
    /// The view-projection matrix for this cascade, converting world space into light clip space.
    /// Importantly, this is derived and stored separately from `view_transform` and `projection` to
    /// ensure shadow stability.
    pub clip_from_world: Mat4,
    /// Size of each shadow map texel in world units.
    pub texel_size: f32,
}

/// Sets up [`Cascades`] for all shadow mapped [`DirectionalLight`]s.
pub fn build_directional_light_cascades(
    directional_light_shadow_map: Res<DirectionalLightShadowMap>,
    views: Query<(Entity, &GlobalTransform, &Projection, &Camera)>,
    mut lights: Query<(
        &GlobalTransform,
        &DirectionalLight,
        &CascadeShadowConfig,
        &mut Cascades,
        Option<&mut FixedFarCascade>,
    )>,
) {
    let views = views
        .iter()
        .filter_map(|(entity, transform, projection, camera)| {
            if camera.is_active {
                Some((entity, projection, transform.to_matrix()))
            } else {
                None
            }
        })
        .collect::<Vec<_>>();

    for (transform, directional_light, cascades_config, mut cascades, mut fixed) in &mut lights {
        if !directional_light.shadow_maps_enabled {
            if let Some(fixed) = fixed.as_mut() {
                fixed.state.clear();
            }
            continue;
        }
        cascades.cascades.clear();

        // It is very important to the numerical and thus visual stability of shadows that
        // `world_from_light` has orthogonal upper-left 3x3 and zero translation.
        // Even though only the direction (i.e. rotation) of the light matters, we don't constrain
        // users to not change any other aspects of the transform - there's no guarantee
        // `transform.to_matrix()` will give us a matrix with our desired properties.
        // Instead, we directly create a good matrix from just the rotation.
        let world_from_light = Mat4::from_quat(transform.rotation());
        // The transpose is the inverse for orthogonal matrices.
        let light_from_world = world_from_light.transpose();

        for (view_entity, projection, world_from_view) in views.iter().copied() {
            let light_view_from_camera = light_from_world * world_from_view;
            let overlap_factor = 1.0 - cascades_config.overlap_proportion;
            let far_bounds = cascades_config.bounds.iter();
            let near_bounds = [cascades_config.minimum_distance]
                .into_iter()
                .chain(far_bounds.clone().map(|bound| overlap_factor * bound));
            let mut view_cascades: Vec<Cascade> = near_bounds
                .zip(far_bounds)
                .map(|(near_bound, far_bound)| {
                    // Negate bounds as -z is camera forward direction.
                    let corners = projection.get_frustum_corners(-near_bound, -far_bound);
                    calculate_cascade(
                        corners,
                        directional_light_shadow_map.size as f32,
                        world_from_light,
                        light_view_from_camera,
                    )
                })
                .collect();
            if let Some(fixed) = fixed.as_mut()
                && let Some(last) = view_cascades.last_mut()
            {
                let current = fixed_cascade(
                    fixed.center,
                    fixed.radius,
                    directional_light_shadow_map.size as f32,
                    world_from_light,
                );
                let refresh_frames = fixed.refresh_frames;
                let state = fixed.state.entry(view_entity).or_default();
                state.advance(current, refresh_frames);
                *last = state.build.clone().unwrap();
            }
            cascades.cascades.insert(view_entity, view_cascades);
        }
        if let Some(fixed) = fixed.as_mut() {
            fixed
                .state
                .retain(|view, _| views.iter().any(|(entity, ..)| entity == view));
        }
    }
}

/// Returns a [`Cascade`] covering the sphere at `center` with `radius`.
fn fixed_cascade(
    center: Vec3,
    radius: f32,
    cascade_texture_size: f32,
    world_from_light: Mat4,
) -> Cascade {
    let light_from_world = world_from_light.transpose();
    let center = light_from_world.transform_point3a(center.into());
    let diameter = (2.0 * radius).ceil();
    cascade_from_light_bounds(
        center - Vec3A::splat(0.5 * diameter),
        center + Vec3A::splat(0.5 * diameter),
        diameter,
        cascade_texture_size,
        world_from_light,
    )
}

/// Returns a [`Cascade`] for the frustum defined by `frustum_corners`.
///
/// The corner vertices should be specified in the following order:
/// first the bottom right, top right, top left, bottom left for the near plane, then similar for the far plane.
///
/// See this [reference](https://developer.download.nvidia.com/SDK/10.5/opengl/src/cascaded_shadow_maps/doc/cascaded_shadow_maps.pdf) for more details.
fn calculate_cascade(
    frustum_corners: [Vec3A; 8],
    cascade_texture_size: f32,
    world_from_light: Mat4,
    light_from_camera: Mat4,
) -> Cascade {
    let mut min = Vec3A::splat(f32::MAX);
    let mut max = Vec3A::splat(f32::MIN);
    for corner_camera_view in frustum_corners {
        let corner_light_view = light_from_camera.transform_point3a(corner_camera_view);
        min = min.min(corner_light_view);
        max = max.max(corner_light_view);
    }

    // NOTE: Use the larger of the frustum slice far plane diagonal and body diagonal lengths as this
    //       will be the maximum possible projection size. Use the ceiling to get an integer which is
    //       very important for floating point stability later. It is also important that these are
    //       calculated using the original camera space corner positions for floating point precision
    //       as even though the lengths using corner_light_view above should be the same, precision can
    //       introduce small but significant differences.
    // NOTE: The size remains the same unless the view frustum or cascade configuration is modified.
    let body_diagonal = (frustum_corners[0] - frustum_corners[6]).length_squared();
    let far_plane_diagonal = (frustum_corners[4] - frustum_corners[6]).length_squared();
    let cascade_diameter = body_diagonal.max(far_plane_diagonal).sqrt().ceil();
    cascade_from_light_bounds(
        min,
        max,
        cascade_diameter,
        cascade_texture_size,
        world_from_light,
    )
}

/// Returns the [`Cascade`] for a light-space box with a square side of
/// `cascade_diameter`.
fn cascade_from_light_bounds(
    min: Vec3A,
    max: Vec3A,
    cascade_diameter: f32,
    cascade_texture_size: f32,
    world_from_light: Mat4,
) -> Cascade {
    // NOTE: If we ensure that cascade_texture_size is a power of 2, then as we made cascade_diameter an
    //       integer, cascade_texel_size is then an integer multiple of a power of 2 and can be
    //       exactly represented in a floating point value.
    let cascade_texel_size = cascade_diameter / cascade_texture_size;
    // NOTE: For shadow stability it is very important that the near_plane_center is at integer
    //       multiples of the texel size to be exactly representable in a floating point value.
    let near_plane_center = Vec3A::new(
        (0.5 * (min.x + max.x) / cascade_texel_size).floor() * cascade_texel_size,
        (0.5 * (min.y + max.y) / cascade_texel_size).floor() * cascade_texel_size,
        // NOTE: max.z is the near plane for right-handed y-up
        max.z,
    );

    // It is critical for `cascade_from_world` to be stable. So rather than forming `world_from_cascade`
    // and inverting it, which risks instability due to numerical precision, we directly form
    // `cascade_from_world` as the reference material suggests.
    let world_from_light_transpose = world_from_light.transpose();
    let cascade_from_world = Mat4::from_cols(
        world_from_light_transpose.x_axis,
        world_from_light_transpose.y_axis,
        world_from_light_transpose.z_axis,
        (-near_plane_center).extend(1.0),
    );
    let world_from_cascade = Mat4::from_cols(
        world_from_light.x_axis,
        world_from_light.y_axis,
        world_from_light.z_axis,
        world_from_light * near_plane_center.extend(1.0),
    );

    // Right-handed orthographic projection, centered at `near_plane_center`.
    // NOTE: This is different from the reference material, as we use reverse Z.
    let r = (max.z - min.z).recip();
    let clip_from_cascade = Mat4::from_cols(
        Vec4::new(2.0 / cascade_diameter, 0.0, 0.0, 0.0),
        Vec4::new(0.0, 2.0 / cascade_diameter, 0.0, 0.0),
        Vec4::new(0.0, 0.0, r, 0.0),
        Vec4::new(0.0, 0.0, 1.0, 1.0),
    );

    let clip_from_world = clip_from_cascade * cascade_from_world;
    Cascade {
        world_from_cascade,
        clip_from_cascade,
        clip_from_world,
        texel_size: cascade_texel_size,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cascade(x: f32) -> Cascade {
        Cascade {
            clip_from_world: Mat4::from_translation(Vec3::new(x, 0., 0.)),
            ..Default::default()
        }
    }

    #[test]
    fn fixed_far_draws_everything_until_a_map_exists() {
        let mut state = FixedFarState::default();
        state.advance(cascade(0.), 4);
        let frame = state.frame().unwrap();
        assert_eq!((frame.slices, frame.clear, frame.complete), (1, true, true));
        // The completed map is sampled as soon as it is drawn.
        assert_eq!(frame.sampled.clip_from_world, cascade(0.).clip_from_world);
    }

    #[test]
    fn fixed_far_spreads_each_map_over_its_frames_and_keeps_sampling_the_last() {
        let mut state = FixedFarState::default();
        state.advance(cascade(0.), 4);
        for phase in 0..4 {
            state.advance(cascade(0.), 4);
            let frame = state.frame().unwrap();
            assert_eq!((frame.phase, frame.slices), (phase, 4));
            assert_eq!(frame.clear, phase == 0);
            assert_eq!(frame.complete, phase == 3);
        }
        state.advance(cascade(0.), 4);
        assert_eq!(state.frame().unwrap().phase, 0);
    }

    #[test]
    fn fixed_far_finishes_a_map_while_the_light_turns() {
        let mut state = FixedFarState::default();
        state.advance(cascade(0.), 3);
        // The light moves every frame.
        let mut completed = Vec::new();
        for frame_index in 1..=6 {
            state.advance(cascade(frame_index as f32), 3);
            let frame = state.frame().unwrap();
            if frame.complete {
                completed.push(frame.sampled.clip_from_world);
            }
            if !frame.complete {
                // Until the map completes, the previous map is sampled.
                assert_eq!(
                    frame.sampled.clip_from_world,
                    state.front.as_ref().unwrap().clip_from_world
                );
            }
        }
        // Two maps complete, each with the projection of its first frame.
        assert_eq!(
            completed,
            vec![cascade(1.).clip_from_world, cascade(4.).clip_from_world]
        );
    }

    #[test]
    fn fixed_far_frame_draws_each_entity_in_exactly_one_share() {
        let frames: Vec<FixedFarFrame> = (0..5)
            .map(|phase| FixedFarFrame {
                phase,
                slices: 5,
                clear: phase == 0,
                complete: phase == 4,
                sampled: Cascade::default(),
            })
            .collect();
        for index in 0..50 {
            let entity = Entity::from_raw_u32(index).unwrap();
            assert_eq!(frames.iter().filter(|f| f.draws(entity)).count(), 1);
        }
    }
}
