"""Normalize a grayscale pair and augment its vector field in the same coordinates."""

import numpy as np


def transform_pair(image, target, diameter, diam_mean, crop, scale_range, training, seed, epoch, index):
    from autosem.models.cellpose import models, train, transforms

    image = train._reshape_norm(
        [image], channels=[0, 0], normalize_params={**models.normalize_default, "normalize": True}
    )[0]
    # Independent of worker scheduling; validation uses the same crop each epoch.
    sequence = np.random.SeedSequence([seed, epoch if training else 0, index])
    np.random.seed(sequence.generate_state(1)[0])
    x, y, _ = transforms.random_rotate_and_resize(
        [image],
        Y=[target],
        rescale=np.array([diameter / diam_mean]),
        scale_range=scale_range if training else 0,
        xy=(crop, crop),
        rotate=training,
        do_flip=training,
    )
    return x[0], y[0]
