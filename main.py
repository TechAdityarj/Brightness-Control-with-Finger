import cv2
import numpy as np
import HandTrackingModule as htm
import screen_brightness_control as sbc
from math import hypot
import time

################################
wCam, hCam = 640, 480
################################

cap = cv2.VideoCapture(0)
cap.set(3, wCam)
cap.set(4, hCam)

detector = htm.handDetector(detectionCon=0.7)
current_brightness = sbc.get_brightness()[0]
pTime = 0

# Set window to full screen
cv2.namedWindow("Brightness Control", cv2.WND_PROP_FULLSCREEN)
cv2.setWindowProperty("Brightness Control", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

while True:
    success, img = cap.read()
    if not success:
        break

    img = detector.findHands(img)
    lmList = detector.findPosition(img, draw=False)

    if len(lmList) != 0:
        # Landmark 4 is Thumb tip, 8 is Index fingertip
        x1, y1 = lmList[4][1], lmList[4][2]
        x2, y2 = lmList[8][1], lmList[8][2]
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2

        cv2.circle(img, (x1, y1), 10, (255, 0, 255), cv2.FILLED)
        cv2.circle(img, (x2, y2), 10, (255, 0, 255), cv2.FILLED)
        cv2.line(img, (x1, y1), (x2, y2), (255, 0, 255), 2)
        cv2.circle(img, (cx, cy), 10, (255, 0, 255), cv2.FILLED)

        length = hypot(x2 - x1, y2 - y1)

        # Hand range 50 - 250 (calibrated for standard distance)
        # Brightness range 0 - 100
        bright = np.interp(length, [50, 250], [0, 100])
        brightBar = np.interp(length, [50, 250], [400, 150])
        
        # Smooth brightness update: only set if change is significant (> 2%)
        if abs(int(bright) - current_brightness) > 2:
            sbc.set_brightness(int(bright))
            current_brightness = int(bright)

        if length < 50:
            cv2.circle(img, (cx, cy), 10, (0, 255, 0), cv2.FILLED)

    # Visual indicators
    cv2.rectangle(img, (50, 150), (85, 400), (255, 0, 0), 3)
    try:
        cv2.rectangle(img, (50, int(brightBar)), (85, 400), (255, 0, 0), cv2.FILLED)
        cv2.putText(img, f'{int(current_brightness)} %', (40, 450), cv2.FONT_HERSHEY_COMPLEX,
                    1, (255, 0, 0), 3)
    except NameError:
        # Initialize brightBar if not yet defined
        cv2.putText(img, f'{int(current_brightness)} %', (40, 450), cv2.FONT_HERSHEY_COMPLEX,
                    1, (255, 0, 0), 3)

    # FPS Counter
    cTime = time.time()
    fps = 1 / (cTime - pTime)
    pTime = cTime
    cv2.putText(img, f'FPS: {int(fps)}', (20, 50), cv2.FONT_HERSHEY_COMPLEX,
                1, (255, 0, 0), 3)

    cv2.imshow("Brightness Control", img)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
