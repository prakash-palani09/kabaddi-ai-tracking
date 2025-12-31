import cv2
import glob

frames = sorted(glob.glob("data/frames/*.jpg"))

for f in frames[:50]:
    img = cv2.imread(f)
    cv2.imshow("Frame Preview", img)
    if cv2.waitKey(100) & 0xFF == ord('q'):
        break

cv2.destroyAllWindows()

