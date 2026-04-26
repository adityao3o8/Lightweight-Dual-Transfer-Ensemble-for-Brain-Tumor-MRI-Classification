import tensorflow as tf
from tensorflow.keras.applications import efficientnet, resnet50
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout, BatchNormalization
from tensorflow.keras.models import Model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

# --- CONFIGURATION ---
CHOSEN_MODEL = 'ResNet50' 

IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 30

# --- AUTOMATIC PREPROCESSING ---
if CHOSEN_MODEL == 'EfficientNetB0':
    preprocess_func = efficientnet.preprocess_input
    save_name = 'efficientnet_model.keras'
else:
    preprocess_func = resnet50.preprocess_input
    save_name = 'resnet50_model.keras'

# --- DATA PREPARATION ---
# We removed manual 1/255 and switched to the official preprocess_func
train_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_func,
    rotation_range=10,
    zoom_range=0.1,
    horizontal_flip=True
)

val_datagen = ImageDataGenerator(preprocessing_function=preprocess_func)

train_generator = train_datagen.flow_from_directory(
    'Training', target_size=IMG_SIZE, batch_size=BATCH_SIZE, class_mode='categorical'
)

val_generator = val_datagen.flow_from_directory(
    'Testing', target_size=IMG_SIZE, batch_size=BATCH_SIZE, class_mode='categorical', shuffle=False
)

# --- MODEL BUILDING ---
if CHOSEN_MODEL == 'EfficientNetB0':
    base_model = tf.keras.applications.EfficientNetB0(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
else:
    base_model = tf.keras.applications.ResNet50(weights='imagenet', include_top=False, input_shape=(224, 224, 3))

base_model.trainable = True
# Freeze the first 100 layers, unfreeze the rest for specific MRI learning
for layer in base_model.layers[:-30]:
    layer.trainable = False

x = GlobalAveragePooling2D()(base_model.output)
x = BatchNormalization()(x) # The shock absorber
x = Dropout(0.5)(x)
outputs = Dense(4, activation='softmax')(x)

model = Model(inputs=base_model.input, outputs=outputs)

# --- THE STABILITY FIX ---
# Ultra-low learning rate (1e-5) to stop the loss from increasing
model.compile(
    optimizer=Adam(learning_rate=0.00001), 
    loss='categorical_crossentropy', 
    metrics=['accuracy']
)

# Callbacks
early_stop = EarlyStopping(monitor='val_loss', patience=6, restore_best_weights=True)
reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, min_lr=1e-7)

# --- TRAIN ---
print(f"\n🔥 Starting STABILIZED training for {CHOSEN_MODEL}...\n")
model.fit(train_generator, validation_data=val_generator, epochs=EPOCHS, callbacks=[early_stop, reduce_lr])

model.save(save_name)