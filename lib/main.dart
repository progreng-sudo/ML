import 'dart:io';
import 'package:flutter/material.dart';
import 'package:camera/camera.dart';
import 'package:path_provider/path_provider.dart';
import 'package:path/path.dart' as path;

Future<void> main() async {
  WidgetsFlutterBinding.ensureInitialized();
  final cameras = await availableCameras();
  runApp(CameraLab7App(cameras: cameras));
}

class CameraLab7App extends StatelessWidget {
  final List<CameraDescription> cameras;
  const CameraLab7App({super.key, required this.cameras});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'ЛР7 — Работа с камерой',
      debugShowCheckedModeBanner: false,
      theme: ThemeData.dark(),
      home: CameraSelectionScreen(cameras: cameras),
    );
  }
}

class CameraSelectionScreen extends StatelessWidget {
  final List<CameraDescription> cameras;
  const CameraSelectionScreen({super.key, required this.cameras});

  @override
  Widget build(BuildContext context) {
    final backCamera = cameras.firstWhere(
      (camera) => camera.lensDirection == CameraLensDirection.back,
      orElse: () => cameras.first,
    );
    final frontCamera = cameras.firstWhere(
      (camera) => camera.lensDirection == CameraLensDirection.front,
      orElse: () => cameras.first,
    );

    return Scaffold(
      appBar: AppBar(title: const Text('Выбор камеры')),
      body: Center(
        child: Column(
          mainAxisAlignment: MainAxisAlignment.center,
          children: [
            ElevatedButton.icon(
              icon: const Icon(Icons.camera_rear),
              label: const Text('Открыть внешнюю камеру'),
              onPressed: () {
                Navigator.push(
                  context,
                  MaterialPageRoute(
                    builder: (_) => CameraScreen(
                      camera: backCamera,
                      cameraName: 'Внешняя камера',
                    ),
                  ),
                );
              },
            ),
            const SizedBox(height: 20),
            ElevatedButton.icon(
              icon: const Icon(Icons.camera_front),
              label: const Text('Открыть фронтальную камеру'),
              onPressed: () {
                Navigator.push(
                  context,
                  MaterialPageRoute(
                    builder: (_) => CameraScreen(
                      camera: frontCamera,
                      cameraName: 'Фронтальная камера',
                    ),
                  ),
                );
              },
            ),
          ],
        ),
      ),
    );
  }
}

class CameraScreen extends StatefulWidget {
  final CameraDescription camera;
  final String cameraName;
  const CameraScreen({
    super.key,
    required this.camera,
    required this.cameraName,
  });

  @override
  State<CameraScreen> createState() => _CameraScreenState();
}

class _CameraScreenState extends State<CameraScreen> {
  late CameraController _controller;
  late Future<void> _initializeControllerFuture;
  String? lastPhotoPath;

  @override
  void initState() {
    super.initState();
    _controller = CameraController(widget.camera, ResolutionPreset.high);
    _initializeControllerFuture = _controller.initialize();
  }

  @override
  void dispose() {
    _controller.dispose();
    super.dispose();
  }

  Future<void> _takePicture() async {
    try {
      await _initializeControllerFuture;
      final picture = await _controller.takePicture();

      // === Новый код: сохраняем фото в галерею ===
      final directory = Directory('/storage/emulated/0/Pictures/CameraLab7');
      if (!await directory.exists()) {
        await directory.create(recursive: true);
      }

      final now = DateTime.now();
      final fileName =
          'photo_${now.day}-${now.month}-${now.year}_${now.hour}-${now.minute}-${now.second}.jpg';
      final newPath = path.join(directory.path, fileName);

      await picture.saveTo(newPath);

      setState(() {
        lastPhotoPath = newPath;
      });

      if (mounted) {
        ScaffoldMessenger.of(context).showSnackBar(
          SnackBar(content: Text('Фото сохранено в галерею: $newPath')),
        );
      }
    } catch (e) {
      debugPrint('Ошибка при создании фото: $e');
      ScaffoldMessenger.of(
        context,
      ).showSnackBar(SnackBar(content: Text('Ошибка: $e')));
    }
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(title: Text(widget.cameraName)),
      body: FutureBuilder<void>(
        future: _initializeControllerFuture,
        builder: (context, snapshot) {
          if (snapshot.connectionState == ConnectionState.done) {
            return Stack(
              fit: StackFit.expand,
              children: [
                CameraPreview(_controller),
                Align(
                  alignment: Alignment.bottomCenter,
                  child: Padding(
                    padding: const EdgeInsets.all(20.0),
                    child: FloatingActionButton(
                      onPressed: _takePicture,
                      child: const Icon(Icons.camera_alt),
                    ),
                  ),
                ),
              ],
            );
          } else {
            return const Center(child: CircularProgressIndicator());
          }
        },
      ),
    );
  }
}
