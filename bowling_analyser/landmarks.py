"""BlazePose (MediaPipe) landmark indices and the skeleton used for drawing."""
NOSE = 0
L_SHOULDER, R_SHOULDER = 11, 12
L_ELBOW, R_ELBOW = 13, 14
L_WRIST, R_WRIST = 15, 16
L_HIP, R_HIP = 23, 24
L_KNEE, R_KNEE = 25, 26
L_ANKLE, R_ANKLE = 27, 28
L_HEEL, R_HEEL = 29, 30
L_FOOT, R_FOOT = 31, 32
N_LANDMARKS = 33

SKELETON = [
    (L_SHOULDER, R_SHOULDER), (L_SHOULDER, L_ELBOW), (L_ELBOW, L_WRIST),
    (R_SHOULDER, R_ELBOW), (R_ELBOW, R_WRIST),
    (L_SHOULDER, L_HIP), (R_SHOULDER, R_HIP), (L_HIP, R_HIP),
    (L_HIP, L_KNEE), (L_KNEE, L_ANKLE), (L_ANKLE, L_FOOT), (L_ANKLE, L_HEEL),
    (R_HIP, R_KNEE), (R_KNEE, R_ANKLE), (R_ANKLE, R_FOOT), (R_ANKLE, R_HEEL),
]

# Joints per bowling arm side. The front leg is the leg opposite the bowling arm.
ARM = {
    "right": dict(shoulder=R_SHOULDER, elbow=R_ELBOW, wrist=R_WRIST,
                  front_hip=L_HIP, front_knee=L_KNEE, front_ankle=L_ANKLE,
                  back_ankle=R_ANKLE),
    "left": dict(shoulder=L_SHOULDER, elbow=L_ELBOW, wrist=L_WRIST,
                 front_hip=R_HIP, front_knee=R_KNEE, front_ankle=R_ANKLE,
                 back_ankle=L_ANKLE),
}
