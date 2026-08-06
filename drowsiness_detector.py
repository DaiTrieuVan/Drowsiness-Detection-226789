import tensorflow as tf

model = tf.keras.models.load_model("drowiness_new6.h5")
model.summary()  # Xem rõ architecture + param count

# Xem learning rate đã lưu
import h5py
with h5py.File("drowiness_new6.h5", "r") as f:
    lr = f["optimizer_weights"]["adam"]["learning_rate"][()]
    print("Saved LR:", lr)