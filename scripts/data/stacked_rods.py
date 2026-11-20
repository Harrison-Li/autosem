"""Overlapping finite rod arrays; front-to-back geometry preserves visible masks."""
import numpy as np
from scipy.ndimage import gaussian_filter, label

import rod_domains

PROFILES = ('stacked_rod_domains',)
DEFAULTS = dict(raft_count_range=[4, 7], raft_size_fraction_range=[0.30, 0.65],
                layer_height_px_range=[8, 18], min_occluded_instances=8)


def validate(settings):
    if set(settings) - set(DEFAULTS):
        raise ValueError('Unknown stacked_rods setting')
    values = {**DEFAULTS, **settings}
    for key, limits in dict(raft_count_range=(2, 12), raft_size_fraction_range=(0.15, 1),
                            layer_height_px_range=(3, 40)).items():
        a = values[key]
        if len(a) != 2 or not all(np.isfinite(a)) or not limits[0] <= a[0] <= a[1] <= limits[1]:
            raise ValueError(f'Invalid stacked_rods.{key}')
    if any(type(n) is not int for n in values['raft_count_range']):
        raise ValueError('Raft counts must be integers')
    if type(values['min_occluded_instances']) is not int or values['min_occluded_instances'] < 1:
        raise ValueError('min_occluded_instances must be a positive integer')


def visible_projection(mask, foreground):
    """Reject an entire proposed particle if its visible footprint is ambiguous."""
    visible = mask & ~foreground
    area = int(visible.sum())
    if area == 0:
        return visible, 'hidden'
    if area < 9 or area < 0.2*mask.sum() or label(visible, np.ones((3, 3)))[1] != 1:
        return visible, 'rejected'
    return visible, 'visible'


def render(config, seed, mode, profile):
    import generate_reference_dataset as base

    settings = {**DEFAULTS, **config.get('stacked_rods', {})}
    rods = {**rod_domains.DEFAULTS, **config.get('rod_domains', {})}
    rng = np.random.default_rng(seed)
    camera = np.random.default_rng(base.common.stable_seed(seed, 'stack-camera'))
    h, w = config['height'], config['width']
    n = int(rng.integers(settings['raft_count_range'][0], settings['raft_count_range'][1]+1))
    length = rng.uniform(*rods['length_px_range'])
    aspect = rng.uniform(*rods['aspect_ratio_range'])
    gap = rng.uniform(*rods['gap_fraction_range'])
    vacancy = rng.uniform(*rods['vacancy_range'])
    step = max(rng.uniform(*settings['layer_height_px_range']), length*1.1/aspect*0.4+1)
    background = camera.uniform(*config['background_level_range'])
    level = max(background+25, camera.uniform(*config['particle_level_range']))
    imaging = dict(detector_azimuth=float(camera.uniform(-np.pi, np.pi)),
                   inclination_gain=0.25, directional_gain=0.10, edge_gain=0.035, edge_width=0.8,
                   blur_sigma=float(camera.uniform(*config['blur_sigma_range'])),
                   astigmatism=float(camera.uniform(0.9, 1.12)),
                   focus_spread=float(camera.uniform(0.4, 1.3)),
                   electron_count=float(np.exp(camera.uniform(*np.log(config['electron_count_range'])))),
                   read_noise=float(camera.uniform(*config['read_noise_range'])),
                   line_noise=float(camera.uniform(0.3, 1.0)), gain_variation=0.035,
                   background_level=float(background), particle_level=float(level))
    image = background + 3*base.field(camera, h, w, 80)
    labels = np.zeros((h, w), dtype=np.uint16)
    layers = np.full((h, w), -1, dtype=np.int16)
    height = np.zeros((h, w), dtype=np.float32)
    objects, centers, diameters, rafts = [], [], [], []
    hidden = rejected = proposed = 0
    # Front arrays are placed first. Rear proposals are conditioned on the visible
    # footprint; no painted particle is subsequently removed from a training mask.
    for depth in reversed(range(n)):
        center = rng.uniform([0.18*w, 0.18*h], [0.82*w, 0.82*h])
        size = rng.uniform(*settings['raft_size_fraction_range'], 2)*[w, h]
        if depth == 0:
            center = np.array([w, h])/2 + rng.normal(0, 0.05*min(h, w), 2)
            size = np.array([w, h])*rng.uniform(0.78, 0.96, 2)
        angle = rng.uniform(-np.pi, np.pi)
        c, s = np.cos(angle), np.sin(angle)
        rotation = np.array([[c, s], [-s, c]])
        long = length*rng.uniform(0.9, 1.1)
        short = long/aspect
        dx, dy = long+short*gap, short*(1+gap)
        cols, rows = max(2, int(size[0]/dx)), max(3, int(size[1]/dy))
        raft_level = level*(0.86+0.18*depth/max(n-1, 1))*camera.uniform(0.96, 1.04)
        before = len(objects)
        for row in range(rows):
            for col in range(cols):
                if rng.random() < vacancy:
                    continue
                u = (col-(cols-1)/2)*dx + (row % 2)*0.025*dx
                v = (row-(rows-1)/2)*dy
                xy = np.array([u, v]) @ rotation + center + rng.normal(0, short*0.018, 2)
                rod_angle = angle + rng.normal(0, 0.009)
                actual_length = long*rng.uniform(0.94, 1.01)
                actual_width = short*rng.uniform(0.94, 1.015)
                mask, surface = rod_domains.rod(rng, actual_length, actual_width, rod_angle)
                x0, y0 = np.rint(xy - np.array(mask.shape[::-1])/2).astype(int)
                xa, ya, xb, yb = max(0, x0), max(0, y0), min(w, x0+mask.shape[1]), min(h, y0+mask.shape[0])
                if xb <= xa or yb <= ya:
                    continue
                crop = mask[ya-y0:yb-y0, xa-x0:xb-x0]
                if not crop.any():
                    continue
                proposed += 1
                if np.any(crop & (layers[ya:yb, xa:xb] == depth)):
                    rejected += 1
                    continue
                visible, status = visible_projection(crop, labels[ya:yb, xa:xb] > 0)
                if status == 'hidden':
                    hidden += 1
                    continue
                if status == 'rejected':
                    rejected += 1
                    continue
                if len(objects) >= 65535:
                    raise ValueError('Too many visible instances for uint16 labels')
                signal = base.surface_response(surface, mask, imaging)
                # Brighter exposed edges, with rear layers slightly dimmer.
                edge = min(row, rows-1-row, col, cols-1-col)
                signal *= 1 + (0.12 if edge == 0 else 0.035 if edge == 1 else 0)
                patch_signal = signal[ya-y0:yb-y0, xa-x0:xb-x0]
                ident = len(objects)+1
                occluders = np.unique(layers[ya:yb, xa:xb][crop & ~visible]).tolist()
                image[ya:yb, xa:xb][visible] = raft_level*camera.lognormal(0, 0.022)*patch_signal[visible]
                labels[ya:yb, xa:xb][visible] = ident
                layers[ya:yb, xa:xb][visible] = depth
                z = (depth+1)*step + surface[ya-y0:yb-y0, xa-x0:xb-x0]
                height[ya:yb, xa:xb][visible] = z[visible]
                py, px = np.nonzero(visible)
                px, py = px+xa, py+ya
                area = len(px)
                projection = int(crop.sum())
                nominal = np.sqrt(actual_length*actual_width)
                objects.append(dict(instance_id=ident, area_px=area,
                    bbox_xyxy=[int(px.min()), int(py.min()), int(px.max())+1, int(py.max())+1],
                    center_xy=xy.tolist(), nominal_diameter_px=float(nominal),
                    surface_profile='short_rods', layer_id=depth, layer_height_px=float((depth+1)*step),
                    orientation_radians=float(rod_angle), length_px=float(actual_length), width_px=float(actual_width),
                    projected_area_in_frame_px=projection, occluded_area_px=projection-area,
                    occluder_layer_ids=occluders,
                    visible_fraction_of_in_frame_projection=area/projection,
                    touches_border=bool(px.min()==0 or py.min()==0 or px.max()==w-1 or py.max()==h-1),
                    ambiguous=False))
                centers.append(xy)
                diameters.append(nominal)
        rafts.append(dict(layer_id=depth, center_xy=center.tolist(), size_xy_px=size.tolist(),
                          rows=rows, columns=cols, angle_radians=float(angle),
                          layer_height_px=float((depth+1)*step), visible_instances=len(objects)-before))
    occluded = sum(o['occluded_area_px'] > 0 for o in objects)
    visible_layers = len({o['layer_id'] for o in objects})
    if occluded < settings['min_occluded_instances'] or visible_layers < 2:
        raise ValueError('Insufficient visible stacking/occlusion; resample the scene')
    stats = base.distribution_statistics(labels, np.asarray(centers), np.asarray(diameters), objects)
    low, high = config['foreground_fraction_range']
    if not low <= stats['foreground_fraction'] <= high:
        raise ValueError(f"Stacked coverage outside [{low}, {high}]: {stats['foreground_fraction']:.3f}")
    # Higher arrays suppress nearby lower surfaces. This changes intensities only.
    shadow = np.clip((gaussian_filter(height, 2.3)-height)/step, 0, 1.5)
    image = base.acquire(camera, image-13*shadow, imaging)
    counts = dict(generated=len(objects)+hidden, visible_including_border=len(objects),
                  visible_excluding_border=sum(not o['touches_border'] for o in objects),
                  ambiguous_visible=0, fully_hidden=hidden, partially_occluded=occluded)
    return image, labels, objects, dict(counts=counts, distribution=stats, appearance=base.image_statistics(image),
        sampled=dict(surface_profile=profile, arrangement='stacked_finite_rod_arrays', rafts=rafts,
                     visible_layers=visible_layers, object_profiles={'short_rods':len(objects)},
                     rod_length_px=float(length), rod_aspect_ratio=float(aspect), gap_fraction=float(gap),
                     vacancy_probability=float(vacancy), layer_height_step_px=float(step),
                     geometry_proposals=proposed, rejected_geometry_proposals=rejected,
                     occlusion_policy='front arrays cover rear particles; reject ambiguous geometry before painting',
                     imaging=imaging))
