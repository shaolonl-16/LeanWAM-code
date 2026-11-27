"""Crop/jitter and camera dropout for current LIBERO observations."""

import random

from torchvision.transforms.v2 import functional as tvF

from leanwam.models.augmentation_config import LIBERO_CAMERA_KEYS


class ObservationAugmentation:
    def __init__(self, options):
        self.options = options

    def __call__(self, images, camera_keys):
        options = self.options
        try:
            camera_ids = [LIBERO_CAMERA_KEYS[key] for key in camera_keys]
        except KeyError as error:
            raise ValueError(f"Unknown LIBERO camera key for augmentation: {error.args[0]}") from error
        if len(images) != len(camera_ids) or not images or len(set(camera_ids)) != len(camera_ids):
            raise ValueError("Expected one image per unique LIBERO camera")
        # Canonical ranking puts overhead first, including the all-dropped fallback.
        kept = sorted(range(len(images)), key=camera_ids.__getitem__)
        if options.camera_dropout_prob > 0 and len(kept) > 1:
            survivors = [i for i in kept if random.random() >= options.camera_dropout_prob]
            kept = survivors or kept[:1]

        magnitude = options.aug_color_jitter
        jitter = (
            None
            if magnitude is None
            else [random.uniform(max(0.0, 1 - magnitude), 1 + magnitude) for _ in range(3)]
        )
        augmented = []
        for i in kept:
            # Use uint8 operations in the original brightness/contrast/saturation order.
            image = tvF.pil_to_tensor(images[i].convert("RGB"))
            if camera_ids[i] == 0 and options.aug_random_crop is not None:
                fraction = (
                    random.uniform(options.aug_random_crop, 1.0)
                    if options.aug_random_scale
                    else options.aug_random_crop
                )
                height, width = image.shape[-2:]
                crop_h, crop_w = max(1, int(height * fraction)), max(1, int(width * fraction))
                top, left = random.randint(0, height - crop_h), random.randint(0, width - crop_w)
                image = image[:, top : top + crop_h, left : left + crop_w]
            if jitter is not None:
                image = tvF.adjust_brightness(image, jitter[0])
                image = tvF.adjust_contrast(image, jitter[1])
                image = tvF.adjust_saturation(image, jitter[2])
            # No resize-back here. FE prepares both encoders at obs_image_size.
            augmented.append(tvF.to_pil_image(image))
        return augmented, [camera_ids[i] for i in kept], False
