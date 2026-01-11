"""
Скрипт для исправления проблем в датасете YOLO
Использование: python fix_dataset.py
"""

import os
import shutil
from pathlib import Path

def main():
    # Путь к датасету
    dataset_path = Path(r"E:\\Yandex_prakt\\mmdetection\\datasets\\minecraft_yolo\\train")

    images_dir = dataset_path / 'images'
    labels_dir = dataset_path / 'labels'

    print("🔧 ИСПРАВЛЕНИЕ ДАТАСЕТА YOLO")
    print("="*50)

    # 1. Создаем резервные копии
    backup_dir = dataset_path.parent / 'backup_before_fix'
    backup_dir.mkdir(exist_ok=True)

    print(f"Создаем резервную копию в: {backup_dir}")

    # 2. Удаляем аннотации без изображений
    print("\n🗑️  Удаление аннотаций без изображений...")

    # Получаем списки файлов
    image_files = list(images_dir.glob('*.*'))
    label_files = list(labels_dir.glob('*.txt'))

    image_names = {img.stem for img in image_files}
    label_names = {label.stem for label in label_files}

    labels_without_images = label_names - image_names

    deleted_count = 0
    for label_name in labels_without_images:
        for label_file in label_files:
            if label_file.stem == label_name:
                # Создаем резервную копию
                backup_path = backup_dir / 'labels' / label_file.name
                backup_path.parent.mkdir(exist_ok=True)
                shutil.copy2(label_file, backup_path)

                # Удаляем файл
                label_file.unlink()
                deleted_count += 1
                break

    print(f"Удалено аннотаций без изображений: {deleted_count}")

    # 3. Создаем пустые аннотации для изображений без аннотаций
    print("\n📝 Создание пустых аннотаций для изображений без аннотаций...")

    images_without_labels = image_names - label_names

    created_count = 0
    for image_name in images_without_labels:
        for image_file in image_files:
            if image_file.stem == image_name:
                # Создаем пустой файл аннотации
                label_file = labels_dir / f"{image_name}.txt"
                label_file.write_text("")  # Пустой файл
                created_count += 1
                break

    print(f"Создано пустых аннотаций: {created_count}")

    # 4. Проверяем пустые аннотации
    print("\n🔍 Проверка пустых аннотаций...")

    label_files = list(labels_dir.glob('*.txt'))
    empty_count = 0

    for label_file in label_files:
        if label_file.stat().st_size == 0:
            empty_count += 1

    print(f"Пустых аннотаций: {empty_count}")
    if empty_count > 0:
        print("⚠️ ВНИМАНИЕ: Есть пустые аннотации. Их нужно заполнить вручную.")

    print("\n✅ Исправление завершено!")
    print(f"Резервная копия сохранена в: {backup_dir}")

if __name__ == "__main__":
    main()
