import cv2
import numpy as np
from mask_utils import crop_black_padding, segment_bird_mask


def extract_hu_feature(image, mask=None):
    """Trích xuất 7 Hu Moments từ mask hình chim."""

    if mask is None:
        roi, _ = crop_black_padding(image)
        mask = segment_bird_mask(roi)

    binary = (mask > 0).astype(np.uint8) * 255

    moments = cv2.moments(binary)
    hu = cv2.HuMoments(moments).flatten()

    # Signed log transform
    hu = np.sign(hu) * np.log10(np.abs(hu) + 1e-30)

    return hu.astype(np.float32)


if __name__ == '__main__':
    path = 'dataset/Processed_Birds/bird_1.jpg'
    image = cv2.imread(path)

    if image is None:
        print('Khong doc duoc anh:', path)
    else:
        feature = extract_hu_feature(image)
        print('Hu:', len(feature), 'chieu')
        print(feature)