# Test notes

The files in `baselines/` record CPU output from ODII 0.1 with torch 2.2.2 and OpenCV 4.9. `cv2.resize` output changes between OpenCV versions, so pytest skips the parity tests if your minor version is different.

ODII now clips YOLOX boxes to the image, which 0.1 didn't. In `yolox-s.json`, one box of `portrait_303818.jpg` was edited to end at the image's right edge (480 px).
