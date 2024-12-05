import numpy as np
import tensorflow as tf
from DataLoader import DataLoader
from EmotionCNN import EmotionCNN
from ModelTrainer import ModelTrainer
from PerformanceAnalyzer import PerformanceAnalyzer
import os



def main():
    # Set random seeds for reproducibility
    np.random.seed(42)
    tf.random.set_seed(42)
    # 1. Initialize DataLoader and load dataset
    print("Loading and preprocessing data...")
    data_path = "../emotion_classification/FER-2013-Dataset"

    data_loader = DataLoader(data_path)
    (train_images, train_labels), (valid_images, valid_labels), (test_images, test_labels) = data_loader.load_fer2013plus()

    #Apply data augmentation
    train_data = data_loader.augment_data(train_images, train_labels)

    # 2. Create and compile the model
    print("\nInitializing model...")
    model = EmotionCNN()
    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    # Create necessary directories
    os.makedirs("logs", exist_ok=True)
    os.makedirs("checkpoints", exist_ok=True)

    # 3. Train the model
    print("\nTraining model...")
    trainer = ModelTrainer(model)
    trainer.train(
        train_data=train_data,
        valid_data=(valid_images, valid_labels),
        epochs=50
    )

    # 4. Evaluate the model
    print("\nEvaluating model...")
    test_metrics = trainer.evaluate((test_images, test_labels))
    print("\nTest metrics:", test_metrics)

    # 5. Analyze and visualize results
    print("\nGenerating performance visualizations...")
    analyzer = PerformanceAnalyzer(model, trainer.history)

    # Plot training history
    analyzer.plot_training_history()

    # Generate confusion matrix
    analyzer.generate_confusion_matrix(test_images, test_labels)

    if __name__ == "__main__":
        try:
            main()
        except KeyboardInterrupt:
            print("\nTraining interrupted by user")
        except Exception as e:
            print(f"\nAn error occurred: {str(e)}")
        finally:
            print("\nProgram finished")
