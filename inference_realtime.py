import cv2, torch
from ultralytics import YOLO
from torchvision import transforms, models

# Load YOLO model
yolo = YOLO("runs/detect/train/weights/best.pt")

# Load ResNet classifier
clf = models.resnet50()
clf.fc = torch.nn.Linear(clf.fc.in_features, 2)
clf.load_state_dict(torch.load("models/resnet_best.pt"))
clf.eval()

preprocess = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor()
])

cap = cv2.VideoCapture(0)  # Webcam
while True:
    ret, frame = cap.read()
    if not ret: break
    results = yolo.predict(frame, conf=0.4)
    for r in results:
        for box in r.boxes:
            x1,y1,x2,y2 = map(int, box.xyxy[0])
            crop = frame[y1:y2, x1:x2]
            crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            input_tensor = preprocess(crop).unsqueeze(0)
            output = clf(input_tensor)
            pred_class = torch.argmax(output, dim=1).item()
            label = "authentic" if pred_class==0 else "counterfeit"
            cv2.rectangle(frame, (x1,y1), (x2,y2), (0,255,0), 2)
            cv2.putText(frame, label, (x1,y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,0,255), 2)
    cv2.imshow("Medicine Pack Verification", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
cap.release()
cv2.destroyAllWindows()
