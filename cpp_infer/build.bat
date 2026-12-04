@echo off
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
cd /d D:\cv\steel-defect-detection\cpp_infer
cl /nologo /EHsc /std:c++17 /O2 /utf-8 /I"D:\cv\steel-defect-detection\cpp_infer\ort\build\native\include" main.cpp "D:\cv\steel-defect-detection\cpp_infer\ort\runtimes\win-x64\native\onnxruntime.lib" /Fe:cpp_demo.exe /Fo:cpp_demo.obj
exit /b %ERRORLEVEL%
