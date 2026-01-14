import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image as keras_image
from PIL import Image
import io


model = tf.keras.models.load_model(r"D:\FastAPI  Project\model\plant_desies_trained_model.keras")



