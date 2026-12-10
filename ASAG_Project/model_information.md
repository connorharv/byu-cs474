# Encoder Model
| layer type        | trainable | frozen |
|-------------------|-----------|--------|
| token_embedding   | 3,906,816 | 0      |
| segment_embedding | 256       | 0      |
| encoders          | 727,040   | 0      |
| linear            | 129       | 0      |
| --- | --- | --- |
| total | 4,634,241 | 0|-

![img.png](images/img.png)
![img_1.png](images/img_1.png)
![img_2.png](images/img_2.png)

# Bert + Encoder Model
| layer type     | trainable | frozen      |
|----------------|-----------|-------------|
| bert           | 0         | 108,891,648 |
| pre_linear     | 196,864   | 0           |
| simple_encoder | 1,845,505 | 0           |
 | --- | --- | --- |
 | total | 2,042,369 | 0 |

![img_3.png](images/img_3.png)
![img_4.png](images/img_4.png)
![img_5.png](images/img_5.png)

# 5 Layer Unfrozen BERT + Encoder Model
| layer type     | trainable | frozen      |
|----------------|-----------|-------------|
| bert           | 5,316,096 | 103,575,552 |
| pre_linear     | 196,864   | 0           |
| simple_encoder | 1,845,505 | 0           |
 | --- | --- | --- |
 | total | 7,358,465 | 103,575,552 |

![img_6.png](images/img_6.png)
![img_7.png](images/img_7.png)
![img_8.png](images/img_8.png)

# 1 Layer Unfrozen BERT + Bi-LSTM + Encoder Model
| layer type     | trainable | frozen      |
|----------------|-----------|-------------|
| bert           | 1,536     | 108,890,112 |
| lstm           | 5,251,072 | 0           |
| norm           | 2,048     | 0           |
| pre_linear     | 262,400   | 0           |
| simple_encoder | 1,845,505 | 0           |
 | --- | --- | --- |
 | total | 7,362,561 | 108,890,112 |

![img_9.png](images/img_9.png)
![img_10.png](images/img_10.png)
![img_11.png](images/img_11.png)