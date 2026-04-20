import gradio as gr
import torch
import timm
from torchvision import transforms
from PIL import Image

class_names = ["angular_leaf_spot", "bean_rust", "healthy"]

model = timm.create_model("efficientnet_b0", pretrained=False, num_classes=3)
model.load_state_dict(torch.load("plant_disease_model.pth", map_location="cpu"))
model.eval()

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

def predict(image):
    image = image.convert("RGB")
    tensor = transform(image).unsqueeze(0)
    
    with torch.no_grad():
        outputs = model(tensor)
        probs = torch.softmax(outputs, dim=1)[0]
    
    return {class_names[i]: float(probs[i]) for i in range(3)}

demo = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="pil"),
    outputs=gr.Label(num_top_classes=3),
    title="Bean Disease Classifier",
    description="Upload a bean leaf image to detect angular leaf spot, bean rust, or healthy.",
    examples=[
        ["example/example_angular.jpg"],
        ["example/example_rust.jpg"],
        ["example/example_healthy.jpg"]
    ]
)

demo.launch()