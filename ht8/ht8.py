import cv2
import numpy as np
import re

path = "image1.png"
img = cv2.imread(path)

if img is None:
    raise FileNotFoundError(f"Не удалось найти файл {path}")

img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

is_not_white = ~((img_rgb[:, :, 0] > 240) & (img_rgb[:, :, 1] > 240) & (img_rgb[:, :, 2] > 240))
rows = np.any(is_not_white, axis=1)
cols = np.any(is_not_white, axis=0)
if rows.any() and cols.any():
    y_min, y_max = np.where(rows)[0][[0, -1]]
    x_min, x_max = np.where(cols)[0][[0, -1]]
    img = img[y_min:y_max + 1, x_min:x_max + 1]

def mono2binary(array: np.ndarray, threshold=0.5):
    boundary = threshold * (np.iinfo(np.uint8).max - np.iinfo(np.uint8).min)
    return (array > boundary).astype(np.uint8)

img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
img_binary = mono2binary(img_gray)

def block_conv(array: np.ndarray, block_size: int) -> np.ndarray:
    h, w = array.shape
    h_new, w_new = (h + block_size - 1) // block_size, (w + block_size - 1) // block_size
    new_array = np.zeros((h_new, w_new), dtype=np.uint8)
    for i in range(0, h, block_size):
        dh = min(block_size, h - i)
        for j in range(0, w, block_size):
            dw = min(block_size, w - j)
            new_array[i // block_size, j // block_size] = int(np.mean(array[i:i+dh, j:j+dw]) > 0.5)
    return new_array

block_size = 50
img_blocked = block_conv(img_binary, block_size)

code_str = ''.join(map(str, img_blocked.flatten()))
w = img_blocked.shape[1]

result = re.findall(rf"(?=(101.{{{w-3}}}000.{{{w-3}}}101))", code_str)

print(len(result))