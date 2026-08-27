import os

data_path = "data/EuroSAT_RGB"

classes = os.listdir(data_path)

print("Classes:")
print(classes)

for class_name in classes:
    class_path = os.path.join(data_path, class_name)
    images = os.listdir(class_path)

    print(class_name, ":", len(images), "images")