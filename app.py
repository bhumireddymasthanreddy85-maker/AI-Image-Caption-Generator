import os
from PIL import Image
from transformers import BlipProcessor, BlipForConditionalGeneration

# Load the pretrained model and processor
processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")

# Load image
image_path = input("Enter image path: ")
try:
    image = Image.open(image_path).convert("RGB")
except FileNotFoundError:
    print("Error: Image file not found.")
    exit()
except Exception as e:
    print("Error:",e)
    exit()


# Process image
inputs = processor(images=image, return_tensors="pt")

# Generate caption
output = model.generate(**inputs)

# Decode and print caption
caption = processor.decode(output[0], skip_special_tokens=True)

print("Generated Caption:")
print(caption)

# Save caption to a text file
with open("outputs/caption.txt", "w") as file:
    file.write(f"Image: {image_path}\n")
    file.write(f"Caption: {caption}\n")

print("\nCaption saved to outputs/caption.txt")