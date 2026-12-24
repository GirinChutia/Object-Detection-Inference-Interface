# Test notes

The files in `baselines/` record CPU output from ODII 0.1 with torch 2.2.2 and OpenCV 4.9. `cv2.resize` output changes between OpenCV versions, so pytest skips the parity tests if your minor version is different.
