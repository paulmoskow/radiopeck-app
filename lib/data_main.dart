import 'dart:convert';
import 'dart:io';
import 'dart:typed_data';

const _dir = r'C:\dev\radiopeck-app\data\app_package';

Future<void> main() async {
  try {
    final stopwatch = Stopwatch()..start();

    // 1. Манифест.
    final manifest = jsonDecode(
      await File('$_dir\\manifest.json').readAsString(),
    ) as Map<String, dynamic>;
    final count = manifest['count'] as int;
    final dim = manifest['dim'] as int;
    print('manifest: count=$count dim=$dim');

    // 2. Каталог станций.
    final stations = jsonDecode(
      await File('$_dir\\stations.json').readAsString(),
    ) as List;
    print('stations: ${stations.length}');
    print('first station: ${stations[0]['name']}');

    // 3. Матрица: сырые байты -> Float32List (без копирования).
    final bytes = await File('$_dir\\embeddings.f32').readAsBytes();
    print('bytes: ${bytes.length} (expected ${count * dim * 4})');
    final matrix = Float32List.view(
      bytes.buffer,
      bytes.offsetInBytes,
      count * dim,
    );
    print('matrix length: ${matrix.length}');
    print('row 0, first 3: ${matrix.sublist(0, 3)}');

    // 4. Проверки целостности.
    final ok = stations.length == count && matrix.length == count * dim;
    print(ok ? 'OK: catalog and matrix are aligned' : 'MISMATCH');
    print('loaded in ${stopwatch.elapsedMilliseconds} ms');
  } catch (e, st) {
    print('ERROR: $e\n$st');
    exit(1);
  }

  // Окно приложения нам не нужно, закрываем процесс.
  exit(0);
}