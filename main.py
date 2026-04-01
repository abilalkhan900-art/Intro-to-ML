import tensorflow as tf
import numpy as np

seed = tf.random.Generator.from_seed(42)
normal_tensor = seed.normal(shape=(3,2))
print(normal_tensor)
uniform_tensor = seed.uniform(shape=(3,2))
print(uniform_tensor)

zeroes_tensor = tf.zeros(shape=(3,2))
print(zeroes_tensor)
ones_tensor = tf.ones(shape=(3,2))
print(ones_tensor)

numpy_arr = np.arange(1,25,dtype=np.int32)
print(numpy_arr)
numpy_tensor = tf.constant(numpy_arr, shape=(2,3,4))
print(numpy_tensor)

rank4_tensor = tf.zeros(shape=(2,3,4,5))
print(rank4_tensor)

print("size", tf.size(rank4_tensor))
print("shape", rank4_tensor.shape)
print("Dimensions", rank4_tensor.ndim)

basic_tensor = tf.constant([[1,2],[3,4]])
print(basic_tensor)
print(basic_tensor + 10)
print(basic_tensor * 10)

tensor_67 = tf.constant([[13,14],[23,24]])
tensor_69 = tf.constant([[1,2],[3,4]])
print(tf.matmul(tensor_67, tensor_69))

print(tf.reshape(tensor_67, shape=(4,1)))
print(tf.transpose(tensor_67))

print(tf.reduce_min(tensor_67))
print(tf.reduce_max(tensor_67))
print(tf.reduce_sum(tensor_67))

# print(tf.math.reduce_std(tensor_67)) this was giving an error
# print(tf.math.reduce_variance(tensor_67)) also this one
print(tf.random.shuffle(tensor_67)) 
# print(tf.sqrt(tensor_67)) error here as well
print(tf.square(tensor_67))
# print(tf.math.log(tensor_67)) error here
