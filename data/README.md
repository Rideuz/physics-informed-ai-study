# Датасет Burgers’ Equation

Эксперимент использует Kaggle Dataset [hridaym25/burgers-equation-dataset](https://www.kaggle.com/datasets/hridaym25/burgers-equation-dataset), версия 1. Скачанный MAT-файл совпадает побайтно с [эталоном Raissi и соавторов](https://github.com/maziarraissi/PINNs/blob/master/appendix/Data/burgers_shock.mat). Архив и исходный MAT остаются локальными. Скрипт загрузки заново скачивает файл и проверяет SHA-256.

| Поле MAT | Размер | Содержание |
| --- | --- | --- |
| x | 256 × 1 | Координата от −1 до 1, равномерная сетка |
| t | 100 × 1 | Время от 0 до 0,99 с шагом 0,01 в безразмерной постановке |
| usol | 256 × 100 | Эталонное поле безразмерной скорости u(x,t) |

SHA-256 MAT: f4d11e6798b8d29b6829984952b04adcc470d9bf70dd7e56c7985cd8e316c4bf
