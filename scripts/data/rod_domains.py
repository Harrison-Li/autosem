"""Packed short rods in differently oriented domains, optionally with other grains."""
from collections import Counter

import numpy as np
from scipy.ndimage import gaussian_filter, label
from scipy.spatial import cKDTree

PROFILES = ('rod_domains', 'mixed_rod_domains')
DEFAULTS = dict(length_px_range=[22, 48], aspect_ratio_range=[2.6, 4.4],
                domain_count_range=[5, 13], gap_fraction_range=[0.13, 0.32],
                vacancy_range=[0.015, 0.11], mixed_fraction_range=[0.25, 0.45])


def validate(settings):
    if set(settings) - set(DEFAULTS):
        raise ValueError('Unknown rod_domains setting')
    bounds = dict(length_px_range=(12, 160), aspect_ratio_range=(2, 6),
                  domain_count_range=(2, 40), gap_fraction_range=(0.08, 0.8),
                  vacancy_range=(0, 0.5), mixed_fraction_range=(0.1, 0.8))
    for key, values in {**DEFAULTS, **settings}.items():
        low, high = bounds[key]
        if len(values) != 2 or not all(np.isfinite(values)) or not low <= values[0] <= values[1] <= high:
            raise ValueError(f'Invalid rod_domains.{key}')
    if any(type(n) is not int for n in settings.get('domain_count_range', DEFAULTS['domain_count_range'])):
        raise ValueError('Domain counts must be integers')


def rod(rng, length, width, angle):
    side = int(np.ceil(length)) + 8
    yy, xx = np.indices((side, side), dtype=float) - (side-1)/2
    x = xx*np.cos(angle) + yy*np.sin(angle)
    y = -xx*np.sin(angle) + yy*np.cos(angle)
    # Superellipse gives a bar with softened ends, rather than a pointed ellipse.
    power = rng.uniform(3.5, 5.5)
    radial = (np.abs(2*x/length)**power + np.abs(2*y/width)**power)**(1/power)
    mask = radial < 1
    surface = width*0.32*np.maximum(0, 1-radial**2)**0.45
    texture = gaussian_filter(rng.normal(size=mask.shape), 0.7)
    surface *= 1 + 0.035*texture
    return mask, surface*mask


def render(config, seed, mode, profile):
    # Import here so the main renderer can dispatch to this module as a CLI or import.
    import generate_reference_dataset as base

    settings = {**DEFAULTS, **config.get('rod_domains', {})}
    rng = np.random.default_rng(seed)
    camera_rng = np.random.default_rng(base.common.stable_seed(seed, 'rod-camera'))
    h, w = config['height'], config['width']
    n = int(rng.integers(settings['domain_count_range'][0], settings['domain_count_range'][1]+1))
    seeds = rng.uniform([0, 0], [w, h], (n, 2))
    yy, xx = np.indices((h, w), dtype=float)
    warp = min(h, w)*rng.uniform(0.015, 0.045)
    points = np.stack((xx + warp*base.field(rng, h, w, w/3),
                       yy + warp*base.field(rng, h, w, h/3)), axis=-1)
    owners = cKDTree(seeds).query(points.reshape(-1, 2))[1].reshape(h, w)
    domain_profiles = ['short_rods']*n
    if profile == 'mixed_rod_domains':
        mixed = max(1, min(n-1, round(n*rng.uniform(*settings['mixed_fraction_range']))))
        for i in rng.choice(n, mixed, replace=False):
            domain_profiles[i] = str(rng.choice(('spheres', 'rounded_grains', 'rounded_cubes', 'rough_spheres')))
    length = rng.uniform(*settings['length_px_range'])
    aspect = rng.uniform(*settings['aspect_ratio_range'])
    gap = rng.uniform(*settings['gap_fraction_range'])
    vacancy = rng.uniform(*settings['vacancy_range'])
    background = camera_rng.uniform(*config['background_level_range'])
    level = max(background+25, camera_rng.uniform(*config['particle_level_range']))
    imaging = dict(detector_azimuth=float(camera_rng.uniform(-np.pi, np.pi)),
                   inclination_gain=0.22, directional_gain=0.10, edge_gain=0.025, edge_width=0.8,
                   blur_sigma=float(camera_rng.uniform(*config['blur_sigma_range'])),
                   astigmatism=float(camera_rng.uniform(0.85, 1.18)),
                   focus_spread=float(camera_rng.uniform(0.3, 1.2)),
                   electron_count=float(np.exp(camera_rng.uniform(*np.log(config['electron_count_range'])))),
                   read_noise=float(camera_rng.uniform(*config['read_noise_range'])),
                   line_noise=float(camera_rng.uniform(0.2, 1.0)), gain_variation=0.04,
                   background_level=float(background), particle_level=float(level))
    image = background + 3*base.field(camera_rng, h, w, 90)
    labels = np.zeros((h, w), dtype=np.uint16)
    objects, centers, diameters, domains = [], [], [], []
    for domain, shape in enumerate(domain_profiles):
        angle = rng.uniform(-np.pi, np.pi)
        long = length*rng.uniform(0.85, 1.15)
        short = long/aspect
        diameter = np.sqrt(long*short)*rng.uniform(0.85, 1.25)
        dx, dy = (long + short*gap, short*(1+gap)) if shape == 'short_rods' else (diameter*1.15, diameter*1.05)
        c, s = np.cos(angle), np.sin(angle)
        rotation = np.array([[c, s], [-s, c]])
        corners = (np.array([[0, 0], [w, 0], [0, h], [w, h]]) - seeds[domain]) @ rotation.T
        xs = np.arange(corners[:, 0].min()-long, corners[:, 0].max()+long, dx)
        ys = np.arange(corners[:, 1].min()-long, corners[:, 1].max()+long, dy)
        bend = rng.uniform(-0.06, 0.06)
        domain_level = level*camera_rng.uniform(0.90, 1.08)
        before = len(objects)
        for row, y in enumerate(ys):
            for x in xs:
                if rng.random() < vacancy:
                    continue
                u = x + (row % 2)*dx*(0.12 if shape == 'short_rods' else 0.5)
                v = y + bend*long*np.sin(u/(long*3))
                center = np.array([u, v]) @ rotation + seeds[domain] + rng.normal(0, short*0.035, 2)
                cx, cy = np.rint(center).astype(int)
                if not (-long/2 < cx < w+long/2 and -long/2 < cy < h+long/2):
                    continue
                if owners[np.clip(cy, 0, h-1), np.clip(cx, 0, w-1)] != domain:
                    continue
                local_angle = angle + bend/3*np.cos(u/(long*3)) + rng.normal(0, 0.015)
                if shape == 'short_rods':
                    actual_length = long*rng.uniform(0.91, 1.02)
                    actual_width = short*rng.uniform(0.88, 1.03)
                    mask, surface = rod(rng, actual_length, actual_width, local_angle)
                    nominal = np.sqrt(actual_length*actual_width)
                else:
                    nominal = diameter*rng.uniform(0.82, 1.08)
                    mask, surface = base.grain(rng, nominal, shape)
                x0, y0 = np.rint(center - np.array(mask.shape[::-1])/2).astype(int)
                xa, ya, xb, yb = max(0, x0), max(0, y0), min(w, x0+mask.shape[1]), min(h, y0+mask.shape[0])
                if xb <= xa or yb <= ya:
                    continue
                crop = mask[ya-y0:yb-y0, xa-x0:xb-x0]
                # Reject the geometry before painting, preserving complete separate objects.
                # No mask erosion, split fragments or unlabelled visible particles.
                if crop.sum() < 9 or label(crop, np.ones((3, 3)))[1] != 1:
                    continue
                if np.any(crop & ((owners[ya:yb, xa:xb] != domain) | (labels[ya:yb, xa:xb] > 0))):
                    continue
                signal = base.surface_response(surface, mask, imaging)[ya-y0:yb-y0, xa-x0:xb-x0]
                ident = len(objects)+1
                labels[ya:yb, xa:xb][crop] = ident
                image[ya:yb, xa:xb][crop] = domain_level*camera_rng.lognormal(0, 0.025)*signal[crop]
                py, px = np.nonzero(crop)
                px, py = px+xa, py+ya
                obj = dict(instance_id=ident, area_px=len(px),
                           bbox_xyxy=[int(px.min()), int(py.min()), int(px.max())+1, int(py.max())+1],
                           center_xy=center.tolist(), nominal_diameter_px=float(nominal), surface_profile=shape,
                           domain_id=domain, orientation_radians=float(local_angle) if shape == 'short_rods' else None,
                           visible_fraction_of_in_frame_projection=1.0,
                           touches_border=bool(px.min()==0 or py.min()==0 or px.max()==w-1 or py.max()==h-1),
                           ambiguous=False)
                if shape == 'short_rods':
                    obj.update(length_px=float(actual_length), width_px=float(actual_width))
                objects.append(obj)
                centers.append(center)
                diameters.append(nominal)
        domains.append(dict(domain_id=domain, surface_profile=shape, angle_radians=float(angle),
                            instances=len(objects)-before, seed_xy=seeds[domain].tolist()))
    shapes = Counter(o['surface_profile'] for o in objects)
    if not shapes.get('short_rods') or (profile == 'mixed_rod_domains' and len(shapes) < 2):
        raise ValueError('Requested morphology missing from visible domains')
    stats = base.distribution_statistics(labels, np.asarray(centers), np.asarray(diameters), objects)
    low, high = config['foreground_fraction_range']
    if not low <= stats['foreground_fraction'] <= high:
        raise ValueError(f"Rod coverage outside [{low}, {high}]: {stats['foreground_fraction']:.3f}")
    image = base.acquire(camera_rng, image, imaging)
    counts = dict(generated=len(objects), visible_including_border=len(objects),
                  visible_excluding_border=sum(not o['touches_border'] for o in objects), ambiguous_visible=0)
    return image, labels, objects, dict(counts=counts, distribution=stats, appearance=base.image_statistics(image),
        sampled=dict(surface_profile=profile, arrangement='oriented_domains', domains=domains,
                     object_profiles=dict(shapes), rod_length_px=float(length), rod_aspect_ratio=float(aspect),
                     gap_fraction=float(gap), vacancy_probability=float(vacancy), imaging=imaging))
