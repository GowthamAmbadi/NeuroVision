import tensorflow as tf
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, GlobalAveragePooling2D, Input
from tensorflow.keras.applications import VGG16, ResNet50
from tensorflow.keras.optimizers import Adam

def build_custom_cnn(input_shape=(224, 224, 3)):
    """
    Builds a custom CNN model for Brain Tumor Detection.
    """
    model = Sequential([
        # Block 1
        Conv2D(32, (3, 3), activation='relu', input_shape=input_shape),
        MaxPooling2D((2, 2)),
        
        # Block 2
        Conv2D(64, (3, 3), activation='relu'),
        MaxPooling2D((2, 2)),
        
        # Block 3
        Conv2D(128, (3, 3), activation='relu'),
        MaxPooling2D((2, 2)),
        
        # Flatten and Dense
        Flatten(),
        Dense(128, activation='relu'),
        Dropout(0.5), # Regularization
        Dense(1, activation='sigmoid') # Binary classification
    ])
    
    model.compile(optimizer=Adam(learning_rate=0.001),
                  loss='binary_crossentropy',
                  metrics=['accuracy'])
    
    return model

def build_vgg16_model(input_shape=(224, 224, 3), weights='imagenet'):
    """
    Builds a VGG16 transfer learning model.
    weights: 'imagenet' for training, None to skip download (e.g. architecture plots).
    """
    base_model = VGG16(weights=weights, include_top=False, input_shape=input_shape)
    
    # Freeze base model layers
    for layer in base_model.layers:
        layer.trainable = False
        
    # Custom head
    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dense(128, activation='relu')(x)
    x = Dropout(0.5)(x)
    output = Dense(1, activation='sigmoid')(x)
    
    model = Model(inputs=base_model.input, outputs=output)
    
    model.compile(optimizer=Adam(learning_rate=0.0001), # Lower learning rate for transfer learning
                  loss='binary_crossentropy',
                  metrics=['accuracy'])
    
    return model

def build_resnet50_model(input_shape=(224, 224, 3), weights='imagenet'):
    """
    Builds a ResNet50 transfer learning model.
    weights: 'imagenet' for training, None to skip download (e.g. architecture plots).
    """
    base_model = ResNet50(weights=weights, include_top=False, input_shape=input_shape)
    
    # Freeze base model layers
    for layer in base_model.layers:
        layer.trainable = False
        
    # Custom head
    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dense(128, activation='relu')(x)
    x = Dropout(0.5)(x)
    output = Dense(1, activation='sigmoid')(x)
    
    model = Model(inputs=base_model.input, outputs=output)
    
    model.compile(optimizer=Adam(learning_rate=0.0001),
                  loss='binary_crossentropy',
                  metrics=['accuracy'])
    
    return model

if __name__ == "__main__":
    # Test model building
    print("Building Custom CNN...")
    cnn = build_custom_cnn()
    cnn.summary()
    
    print("\nBuilding VGG16...")
    vgg = build_vgg16_model()
    # vgg.summary() # Commented out to save space
    print("VGG16 built successfully.")

    print("\nBuilding ResNet50...")
    resnet = build_resnet50_model()
    # resnet.summary()
    print("ResNet50 built successfully.")
