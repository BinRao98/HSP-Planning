import math
import numpy
import numpy as np
import torch
import cv2


def to_tensor(data):
    if isinstance(data, dict):
        return {k: to_tensor(v) for k, v in data.items()}
    elif isinstance(data, numpy.ndarray):
        if data.dtype == numpy.float64:
            return torch.from_numpy(data).float()
        else:
            return torch.from_numpy(data)
    elif isinstance(data, numpy.number):
        return torch.tensor(data).float()
    elif isinstance(data, list):
        return data
    elif isinstance(data, int):
        return torch.tensor(data)
    elif isinstance(data, tuple):
        return to_tensor(data[0])
    else:
        print(type(data), data)
        raise NotImplementedError


def to_numpy(data):
    if isinstance(data, dict):
        return {k: to_numpy(v) for k, v in data.items()}
    elif isinstance(data, torch.Tensor):
        if data.requires_grad:
            return data.detach().cpu().numpy()
        else:
            return data.cpu().numpy()
    else:
        print(type(data), data)
        raise NotImplementedError


def to_device(data, device):
    if isinstance(data, dict):
        return {k: to_device(v, device) for k, v in data.items()}
    elif isinstance(data, torch.Tensor):
        return data.to(device)
    else:
        raise NotImplementedError


def shift_and_rotate_img(img, shift, angle, resolution, cval=-200):
    """
    img: (H, W, C)
    shift: (H_shift, W_shift, 0)
    resolution: float
    angle: float
    """
    rows, cols = img.shape[:2]
    shift = shift / resolution
    translation_matrix = np.float32([[1, 0, shift[1]], [0, 1, shift[0]]])
    translated_img = cv2.warpAffine(
        img, translation_matrix, (cols, rows), borderValue=cval
    )
    M = cv2.getRotationMatrix2D((cols / 2, rows / 2), math.degrees(angle), 1)
    rotated_img = cv2.warpAffine(translated_img, M, (cols, rows), borderValue=cval)
    if len(img.shape) == 3 and len(rotated_img.shape) == 2:
        rotated_img = rotated_img[..., np.newaxis]
    return rotated_img.astype(np.float32)


def crop_img_from_center(img, crop_size):
    h, w = img.shape[:2]
    h_crop, w_crop = crop_size
    h_start = (h - h_crop) // 2
    w_start = (w - w_crop) // 2
    return img[h_start : h_start + h_crop, w_start : w_start + w_crop].astype(
        np.float32
    )
