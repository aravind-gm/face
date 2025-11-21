@echo off
REM Facial Expression Recognition Project - Helper Script
REM This script provides easy access to common project commands

:menu
cls
echo ====================================================================
echo        FACIAL EXPRESSION RECOGNITION PROJECT
echo ====================================================================
echo.
echo Please select an option:
echo.
echo 1. Check Setup and Environment
echo 2. Preprocess Datasets
echo 3. Train Model (Simple CNN)
echo 4. Train Model (ResNet50)
echo 5. Evaluate Model
echo 6. Make Predictions
echo 7. Install Dependencies
echo 8. Open Jupyter Notebook
echo 9. Exit
echo.
echo ====================================================================
set /p choice="Enter your choice (1-9): "

if "%choice%"=="1" goto check_setup
if "%choice%"=="2" goto preprocess
if "%choice%"=="3" goto train_simple
if "%choice%"=="4" goto train_resnet
if "%choice%"=="5" goto evaluate
if "%choice%"=="6" goto predict
if "%choice%"=="7" goto install
if "%choice%"=="8" goto jupyter
if "%choice%"=="9" goto end
goto menu

:check_setup
cls
echo Checking setup...
python setup.py
pause
goto menu

:preprocess
cls
echo Preprocessing datasets...
echo.
set /p input_dir="Enter input directory (default: data\raw): "
if "%input_dir%"=="" set input_dir=data\raw

set /p output_dir="Enter output directory (default: data\combined): "
if "%output_dir%"=="" set output_dir=data\combined

python src\data_preprocessing.py --input_dir %input_dir% --output_dir %output_dir%
pause
goto menu

:train_simple
cls
echo Training Simple CNN model...
echo.
set /p epochs="Enter number of epochs (default: 50): "
if "%epochs%"=="" set epochs=50

set /p batch_size="Enter batch size (default: 32): "
if "%batch_size%"=="" set batch_size=32

python src\train.py --model_name simple_cnn --epochs %epochs% --batch_size %batch_size% --grayscale
pause
goto menu

:train_resnet
cls
echo Training ResNet50 model...
echo.
set /p epochs="Enter number of epochs (default: 50): "
if "%epochs%"=="" set epochs=50

set /p batch_size="Enter batch size (default: 16): "
if "%batch_size%"=="" set batch_size=16

python src\train.py --model_name resnet --img_size 224 --epochs %epochs% --batch_size %batch_size%
pause
goto menu

:evaluate
cls
echo Evaluating model...
echo.
set /p model_path="Enter model path (e.g., models\saved_models\best_model_20231118_123456.h5): "

if "%model_path%"=="" (
    echo Error: Model path is required!
    pause
    goto menu
)

python src\evaluate.py --model_path %model_path%
pause
goto menu

:predict
cls
echo Making predictions...
echo.
echo 1. Single image
echo 2. Directory of images
echo.
set /p pred_choice="Choose option (1 or 2): "

set /p model_path="Enter model path: "

if "%pred_choice%"=="1" (
    set /p image_path="Enter image path: "
    python src\predict.py --model_path %model_path% --image_path %image_path%
) else (
    set /p image_dir="Enter image directory: "
    python src\predict.py --model_path %model_path% --image_dir %image_dir%
)
pause
goto menu

:install
cls
echo Installing dependencies...
pip install -r requirements.txt
echo.
echo Installation complete!
pause
goto menu

:jupyter
cls
echo Starting Jupyter Notebook...
jupyter notebook
pause
goto menu

:end
echo.
echo Thank you for using the Facial Expression Recognition project!
echo.
exit
