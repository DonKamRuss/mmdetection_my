import cv2
import numpy as np
import os
import shutil
import random
import yaml
import time
from datetime import datetime

class AugmentationPipeline:
    def __init__(self, augment_train=True, augment_val=True, augment_test=True):
        self.augment_train = augment_train
        self.augment_val = augment_val
        self.augment_test = augment_test
        
    def apply_random_brightness(self, image, bboxes):
        """Аугментация: случайная яркость"""
        value = random.uniform(0.5, 1.5)
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        hsv = np.array(hsv, dtype=np.float64)
        hsv[:, :, 1] = hsv[:, :, 1] * value
        hsv[:, :, 1][hsv[:, :, 1] > 255] = 255
        hsv[:, :, 2] = hsv[:, :, 2] * value
        hsv[:, :, 2][hsv[:, :, 2] > 255] = 255
        hsv = np.array(hsv, dtype=np.uint8)
        image = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        return image, bboxes
    
    def apply_random_rotation(self, image, bboxes):
        """Аугментация: случайный поворот (максимум 15 градусов)"""
        angle = random.uniform(-15, 15)
        h, w = image.shape[:2]
        center = (w // 2, h // 2)
        
        # Матрица поворота
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        rotated_image = cv2.warpAffine(image, M, (w, h), 
                                      flags=cv2.INTER_LINEAR,
                                      borderMode=cv2.BORDER_REFLECT)
        
        # Преобразование bounding boxes
        if bboxes.size > 0:
            rotated_bboxes = []
            for bbox in bboxes:
                # bbox содержит [x_min, y_min, x_max, y_max, class_id]
                if len(bbox) >= 4:  # Проверяем, что есть хотя бы 4 координаты
                    x_min, y_min, x_max, y_max = bbox[:4]
                    class_id = bbox[4] if len(bbox) > 4 else 0
                    
                    # Преобразование координат углов
                    corners = np.array([
                        [x_min, y_min],
                        [x_max, y_min],
                        [x_max, y_max],
                        [x_min, y_max]
                    ])
                    
                    # Добавление единичного столбца для аффинного преобразования
                    corners_homogeneous = np.column_stack([corners, np.ones(4)])
                    
                    # Применение поворота
                    rotated_corners = np.dot(corners_homogeneous, M.T)
                    
                    # Новые координаты bbox
                    new_x_min = max(0, rotated_corners[:, 0].min())
                    new_y_min = max(0, rotated_corners[:, 1].min())
                    new_x_max = min(w, rotated_corners[:, 0].max())
                    new_y_max = min(h, rotated_corners[:, 1].max())
                    
                    # Проверка на валидность bbox
                    if new_x_max > new_x_min and new_y_max > new_y_min:
                        rotated_bboxes.append([new_x_min, new_y_min, new_x_max, new_y_max, class_id])
            
            rotated_bboxes = np.array(rotated_bboxes) if rotated_bboxes else np.array([])
        else:
            rotated_bboxes = bboxes
        
        return rotated_image, rotated_bboxes
    
    def apply_random_flip(self, image, bboxes):
        """Аугментация: случайное зеркальное отражение"""
        if random.random() > 0.5:
            # Горизонтальный флип
            flipped_image = cv2.flip(image, 1)
            
            if bboxes.size > 0:
                h, w = image.shape[:2]
                flipped_bboxes = []
                for bbox in bboxes:
                    if len(bbox) >= 4:
                        x_min, y_min, x_max, y_max = bbox[:4]
                        class_id = bbox[4] if len(bbox) > 4 else 0
                        
                        # Отражение координат
                        new_x_min = w - x_max
                        new_x_max = w - x_min
                        
                        # Проверка на валидность координат
                        if new_x_max > new_x_min:
                            flipped_bboxes.append([new_x_min, y_min, new_x_max, y_max, class_id])
                
                flipped_bboxes = np.array(flipped_bboxes) if flipped_bboxes else np.array([])
            else:
                flipped_bboxes = bboxes
                
            return flipped_image, flipped_bboxes
        
        return image, bboxes
    
    def apply_noise(self, image, bboxes):
        """Аугментация: добавление случайного шума"""
        noise = np.random.normal(0, random.uniform(0.5, 2.0), image.shape).astype(np.uint8)
        noisy_image = cv2.add(image, noise)
        return noisy_image, bboxes
    
    def apply_augmentations(self, image, bboxes, augmentations=3):
        """Применение заданного количества аугментаций"""
        aug_methods = [
            self.apply_random_brightness,
            self.apply_random_flip,
            self.apply_noise,
            self.apply_random_rotation
        ]
        
        # Выбираем случайные аугментации
        selected_augs = random.sample(aug_methods, min(augmentations, len(aug_methods)))
        
        current_image = image.copy()
        current_bboxes = bboxes.copy() if bboxes.size > 0 else bboxes
        
        for aug_method in selected_augs:
            current_image, current_bboxes = aug_method(current_image, current_bboxes)
            
        return current_image, current_bboxes

def read_yolo_annotations(txt_path, img_width, img_height):
    """Чтение YOLO аннотаций"""
    bboxes = []
    if os.path.exists(txt_path):
        with open(txt_path, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) == 5:
                    class_id = int(parts[0])
                    x_center = float(parts[1])
                    y_center = float(parts[2])
                    width = float(parts[3])
                    height = float(parts[4])
                    
                    # Конвертация в формат x_min, y_min, x_max, y_max
                    x_min = (x_center - width/2) * img_width
                    y_min = (y_center - height/2) * img_height
                    x_max = (x_center + width/2) * img_width
                    y_max = (y_center + height/2) * img_height
                    
                    bboxes.append([x_min, y_min, x_max, y_max, class_id])
    
    return np.array(bboxes) if bboxes else np.array([])

def write_yolo_annotations(txt_path, bboxes, img_width, img_height):
    """Запись YOLO аннотаций"""
    with open(txt_path, 'w') as f:
        for bbox in bboxes:
            if len(bbox) >= 5:
                x_min, y_min, x_max, y_max, class_id = bbox[:5]
                
                # Конвертация в YOLO формат
                x_center = ((x_min + x_max) / 2) / img_width
                y_center = ((y_min + y_max) / 2) / img_height
                width = (x_max - x_min) / img_width
                height = (y_max - y_min) / img_height
                
                # Проверка на валидность координат
                if (0 <= x_center <= 1 and 0 <= y_center <= 1 and 
                    width > 0 and height > 0 and
                    x_center - width/2 >= 0 and x_center + width/2 <= 1 and
                    y_center - height/2 >= 0 and y_center + height/2 <= 1):
                    
                    f.write(f"{int(class_id)} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}\n")

def print_progress_bar(iteration, total, prefix='', suffix='', length=50, fill='█'):
    """
    Выводит прогресс-бар в консоль
    """
    percent = ("{0:.1f}").format(100 * (iteration / float(total)))
    filled_length = int(length * iteration // total)
    bar = fill * filled_length + '░' * (length - filled_length)
    
    # Добавляем время
    current_time = datetime.now().strftime("%H:%M:%S")
    
    print(f'\r{current_time} |{prefix}| {bar} | {percent}% {suffix}', end='', flush=True)
    
    if iteration == total:
        print()

def process_dataset(input_dir, output_dir, augment=True, num_augmentations=3, subset_name='train'):
    """Обработка датасета с аугментацией"""
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(os.path.join(output_dir, 'images'), exist_ok=True)
    os.makedirs(os.path.join(output_dir, 'labels'), exist_ok=True)
    
    aug_pipeline = AugmentationPipeline()
    
    # Получаем список изображений
    images_dir = os.path.join(input_dir, 'images')
    if not os.path.exists(images_dir):
        print(f"⚠️ Директория с изображениями не найдена: {images_dir}")
        return 0, 0
    
    image_files = [f for f in os.listdir(images_dir) 
                  if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))]
    
    total_images = len(image_files)
    start_time = time.time()
    
    print(f"\n{'='*60}")
    print(f"Обработка {subset_name.upper()}:")
    print(f"{'='*60}")
    print(f"Найдено изображений: {total_images}")
    print(f"Аугментация: {'ДА' if augment else 'НЕТ'}")
    print(f"Количество аугментаций на изображение: {num_augmentations if augment else 0}")
    print(f"{'='*60}")
    
    processed_count = 0
    augmented_count = 0
    
    for idx, img_file in enumerate(image_files, 1):
        try:
            # Обновляем прогресс-бар
            suffix = f"{idx}/{total_images} | Файл: {img_file[:30]}..."
            print_progress_bar(idx, total_images, prefix=f'{subset_name.upper():10}', suffix=suffix)
            
            # Копирование оригинала
            img_path = os.path.join(images_dir, img_file)
            label_path = os.path.join(input_dir, 'labels', 
                                     os.path.splitext(img_file)[0] + '.txt')
            
            # Сохранение оригинала
            shutil.copy2(img_path, os.path.join(output_dir, 'images', img_file))
            if os.path.exists(label_path):
                shutil.copy2(label_path, os.path.join(output_dir, 'labels', 
                                                     os.path.splitext(img_file)[0] + '.txt'))
            
            processed_count += 1
            
            # Применение аугментаций, если требуется
            if augment and num_augmentations > 0:
                # Чтение изображения
                image = cv2.imread(img_path)
                if image is None:
                    print(f"\n⚠️ Не удалось загрузить изображение: {img_file}")
                    continue
                    
                h, w = image.shape[:2]
                
                # Чтение аннотаций
                bboxes = read_yolo_annotations(label_path, w, h)
                
                # Применение аугментаций
                for aug_idx in range(num_augmentations):
                    aug_image, aug_bboxes = aug_pipeline.apply_augmentations(
                        image.copy(), bboxes.copy() if bboxes.size > 0 else bboxes,
                        augmentations=num_augmentations
                    )
                    
                    # Сохранение аугментированного изображения
                    aug_img_name = f"{os.path.splitext(img_file)[0]}_aug{aug_idx+1}.jpg"
                    aug_img_path = os.path.join(output_dir, 'images', aug_img_name)
                    
                    # Сохранение изображения
                    success = cv2.imwrite(aug_img_path, aug_image)
                    if not success:
                        print(f"\n⚠️ Не удалось сохранить изображение: {aug_img_name}")
                        continue
                    
                    # Сохранение аугментированных аннотаций
                    if aug_bboxes.size > 0:
                        aug_txt_name = f"{os.path.splitext(img_file)[0]}_aug{aug_idx+1}.txt"
                        aug_txt_path = os.path.join(output_dir, 'labels', aug_txt_name)
                        write_yolo_annotations(aug_txt_path, aug_bboxes, w, h)
                    elif os.path.exists(label_path):
                        # Если нет bboxes после аугментации, но был оригинальный файл
                        aug_txt_name = f"{os.path.splitext(img_file)[0]}_aug{aug_idx+1}.txt"
                        aug_txt_path = os.path.join(output_dir, 'labels', aug_txt_name)
                        # Копируем оригинальный файл
                        shutil.copy2(label_path, aug_txt_path)
                    
                    augmented_count += 1
                    
        except Exception as e:
            print(f"\n⚠️ Ошибка при обработке файла {img_file}: {str(e)}")
            continue
    
    # Расчет времени
    elapsed_time = time.time() - start_time
    avg_time_per_image = elapsed_time / total_images if total_images > 0 else 0
    
    # Вывод статистики
    print(f"\n{'='*60}")
    print(f"СТАТИСТИКА {subset_name.upper()}:")
    print(f"{'='*60}")
    print(f"Обработано изображений: {processed_count}")
    print(f"Создано аугментированных версий: {augmented_count}")
    print(f"Всего файлов: {processed_count + augmented_count}")
    print(f"Общее время обработки: {elapsed_time:.2f} сек")
    if total_images > 0:
        print(f"Среднее время на изображение: {avg_time_per_image:.2f} сек")
    print(f"{'='*60}")
    
    return processed_count, augmented_count

def create_yaml_config(input_dataset_path, output_dataset_path):
    """Создание или обновление YAML конфигурации"""
    yaml_path = os.path.join(input_dataset_path, 'data_voc.yaml')
    
    if os.path.exists(yaml_path):
        with open(yaml_path, 'r') as f:
            config = yaml.safe_load(f)
    else:
        # Создание базовой конфигурации
        config = {
            'path': output_dataset_path,
            'train': 'train/images',
            'val': 'val/images',
            'test': 'test/images',
            'nc': 0,  # Будет обновлено после обработки
            'names': []
        }
    
    # Обновление путей
    config['path'] = output_dataset_path
    config['train'] = 'train/images'
    config['val'] = 'val/images'
    config['test'] = 'test/images'
    
    # Поиск классов в train аннотациях
    train_labels_dir = os.path.join(output_dataset_path, 'train', 'labels')
    class_names = {}
    
    if os.path.exists(train_labels_dir):
        for txt_file in os.listdir(train_labels_dir):
            if txt_file.endswith('.txt'):
                with open(os.path.join(train_labels_dir, txt_file), 'r') as f:
                    for line in f:
                        parts = line.strip().split()
                        if parts:
                            class_id = int(parts[0])
                            class_names[class_id] = f'class_{class_id}'
    
    # Сортируем по ID класса
    sorted_class_ids = sorted(class_names.keys())
    config['nc'] = len(sorted_class_ids)
    config['names'] = [class_names[class_id] for class_id in sorted_class_ids]
    
    # Сохранение конфигурации
    output_yaml_path = os.path.join(output_dataset_path, 'data_voc.yaml')
    with open(output_yaml_path, 'w') as f:
        yaml.dump(config, f, default_flow_style=False)
    
    print(f"✓ YAML конфигурация создана: {output_yaml_path}")
    print(f"✓ Количество классов: {config['nc']}")
    print(f"✓ Имена классов: {config['names']}")
    
    return output_yaml_path, config['nc'], config['names']

def main():
    # Пути к исходному и целевому датасетам
    source_dataset = r'E:\Yandex_prakt\mmdetection\datasets\minecraft_yolo'
    output_dataset = r'E:\Yandex_prakt\mmdetection\datasets\minecraft_yolo_augmented'
    
    print("\n" + "="*60)
    print("СТАРТ ПРОЦЕССА АУГМЕНТАЦИИ ДАТАСЕТА")
    print("="*60)
    print(f"Исходный датасет: {source_dataset}")
    print(f"Целевой датасет: {output_dataset}")
    print("="*60)
    
    total_start_time = time.time()
    total_stats = {}
    
    try:
        # Проверка существования исходного датасета
        if not os.path.exists(source_dataset):
            print(f"❌ Исходный датасет не найден: {source_dataset}")
            return
        
        print(f"✓ Исходный датасет найден")
        
        # Train - с аугментацией
        print("\n" + "="*60)
        print("НАЧАЛО ОБРАБОТКИ TRAIN ДАТАСЕТА")
        print("="*60)
        
        train_input = os.path.join(source_dataset, 'train')
        if os.path.exists(train_input):
            train_processed, train_augmented = process_dataset(
                train_input,
                os.path.join(output_dataset, 'train'),
                augment=True,
                num_augmentations=3,
                subset_name='train'
            )
            total_stats['train'] = {'processed': train_processed, 'augmented': train_augmented}
        else:
            print(f"⚠️ Директория train не найдена: {train_input}")
            total_stats['train'] = {'processed': 0, 'augmented': 0}
        
        # Val - с аугментацией (можно уменьшить количество аугментаций)
        print("\n" + "="*60)
        print("НАЧАЛО ОБРАБОТКИ VAL ДАТАСЕТА")
        print("="*60)
        
        val_input = os.path.join(source_dataset, 'val')
        if os.path.exists(val_input):
            val_processed, val_augmented = process_dataset(
                val_input,
                os.path.join(output_dataset, 'val'),
                augment=True,
                num_augmentations=1,
                subset_name='val'
            )
            total_stats['val'] = {'processed': val_processed, 'augmented': val_augmented}
        else:
            print(f"⚠️ Директория val не найдена: {val_input}")
            total_stats['val'] = {'processed': 0, 'augmented': 0}
        
        # Test - без аугментации или с минимальной
        print("\n" + "="*60)
        print("НАЧАЛО ОБРАБОТКИ TEST ДАТАСЕТА")
        print("="*60)
        
        test_input = os.path.join(source_dataset, 'test')
        if os.path.exists(test_input):
            test_processed, test_augmented = process_dataset(
                test_input,
                os.path.join(output_dataset, 'test'),
                augment=False,
                num_augmentations=0,
                subset_name='test'
            )
            total_stats['test'] = {'processed': test_processed, 'augmented': test_augmented}
        else:
            print(f"⚠️ Директория test не найдена: {test_input}")
            total_stats['test'] = {'processed': 0, 'augmented': 0}
        
        # Создание/обновление YAML конфигурации
        print("\n" + "="*60)
        print("СОЗДАНИЕ КОНФИГУРАЦИОННОГО ФАЙЛА")
        print("="*60)
        
        yaml_path, num_classes, class_names = create_yaml_config(source_dataset, output_dataset)
        
        # Расчет общего времени
        total_elapsed_time = time.time() - total_start_time
        
        # Итоговая статистика
        print("\n" + "="*80)
        print("ИТОГОВАЯ СТАТИСТИКА АУГМЕНТАЦИИ")
        print("="*80)
        
        total_processed = 0
        total_augmented = 0
        total_images_final = 0
        
        print(f"{'Субсет':<10} | {'Оригиналов':<12} | {'Аугментаций':<12} | {'Всего изображений':<18}")
        print("-"*60)
        
        for subset, stats in total_stats.items():
            total_images = stats['processed'] + stats['augmented']
            print(f"{subset:<10} | {stats['processed']:<12} | {stats['augmented']:<12} | {total_images:<18}")
            
            total_processed += stats['processed']
            total_augmented += stats['augmented']
            total_images_final += total_images
        
        print("-"*60)
        print(f"{'ИТОГО':<10} | {total_processed:<12} | {total_augmented:<12} | {total_images_final:<18}")
        
        print("\n" + "="*80)
        print("ДОПОЛНИТЕЛЬНАЯ ИНФОРМАЦИЯ")
        print("="*80)
        print(f"Количество классов: {num_classes}")
        print(f"Имена классов: {class_names}")
        print(f"Конфигурационный файл: {yaml_path}")
        print(f"Общее время выполнения: {total_elapsed_time:.2f} сек")
        if total_images_final > 0:
            print(f"Среднее время на изображение: {total_elapsed_time/total_images_final:.3f} сек")
        
        # Проверка выходных директорий
        print("\n" + "="*80)
        print("ПРОВЕРКА ВЫХОДНЫХ ДИРЕКТОРИЙ")
        print("="*80)
        
        for subset in ['train', 'val', 'test']:
            images_dir = os.path.join(output_dataset, subset, 'images')
            labels_dir = os.path.join(output_dataset, subset, 'labels')
            
            if os.path.exists(images_dir):
                images_count = len([f for f in os.listdir(images_dir) 
                                  if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))])
                
                labels_count = 0
                if os.path.exists(labels_dir):
                    labels_count = len([f for f in os.listdir(labels_dir) 
                                      if f.lower().endswith('.txt')])
                
                print(f"{subset.upper():<10} | Изображений: {images_count:<6} | Аннотаций: {labels_count}")
        
        print("\n" + "="*80)
        print("АУГМЕНТАЦИЯ УСПЕШНО ЗАВЕРШЕНА! ✅")
        print("="*80)
        
    except Exception as e:
        print(f"\n❌ ОШИБКА ВО ВРЕМЯ АУГМЕНТАЦИИ: {str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()