import os

dataset_path = 'brain_tumor_dataset'
classes = ['yes', 'no']

print("Dataset Analysis Report")
print("=======================")

if not os.path.exists(dataset_path):
    print(f"Error: Dataset directory '{dataset_path}' not found.")
else:
    for cls in classes:
        cls_path = os.path.join(dataset_path, cls)
        if os.path.exists(cls_path):
            count = len(os.listdir(cls_path))
            print(f"Class '{cls}': {count} images")
        else:
            print(f"Class '{cls}' directory not found.")
