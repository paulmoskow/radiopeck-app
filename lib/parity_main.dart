import 'dart:convert';
import 'dart:io';
import 'dart:math' as math;
import 'dart:typed_data';

import 'package:dart_sentencepiece_tokenizer/dart_sentencepiece_tokenizer.dart';
import 'package:flutter/widgets.dart';
import 'package:flutter_onnxruntime/flutter_onnxruntime.dart';

const _root = r'C:\dev\radiopeck-app';

Future<void> main() async {
  // Нужно, чтобы плагин с нативным кодом мог работать до runApp.
  WidgetsFlutterBinding.ensureInitialized();

  try {
    // 1. Эталон из Python.
    final refText = await File('$_root\\tools\\reference.json').readAsString();
    final records = jsonDecode(refText) as List;

    // 2. Токенайзер и модель загружаем один раз.
    final tokenizer = await HuggingFaceTokenizerLoader.fromJsonFile(
      '$_root\\assets\\model\\tokenizer.json',
    );
    final ort = OnnxRuntime();
    final session = await ort.createSession('$_root\\model_onnx\\model.onnx');

    // 3. Все запросы.
    var worstCosine = 1.0;
    var worstQuery = '';
    var idsMismatch = 0;
    final stopwatch = Stopwatch();
    var totalMs = 0;

    for (final r in records) {
      final query = r['query'] as String;
      final expected = _flatten(r['embedding'] as List);
      final expectedIds = List<int>.from(r['ids'] as List);

      stopwatch
        ..reset()
        ..start();

      final ids = List<int>.from(tokenizer.encode('query: $query').ids);
      if (ids.length != expectedIds.length) idsMismatch++;
      final mask = List<int>.filled(ids.length, 1);

      final outputs = await session.run({
        'input_ids': await OrtValue.fromList(
          Int64List.fromList(ids),
          [1, ids.length],
        ),
        'attention_mask': await OrtValue.fromList(
          Int64List.fromList(mask),
          [1, mask.length],
        ),
      });
      final actual = _flatten(await outputs['sentence_embedding']!.asList());

      stopwatch.stop();
      totalMs += stopwatch.elapsedMilliseconds;

      final cosine =
          _dot(actual, expected) / (_norm(actual) * _norm(expected));
      if (cosine < worstCosine) {
        worstCosine = cosine;
        worstQuery = query;
      }
    }

    // 4. Итог.
    print('queries: ${records.length}');
    print('worst cosine: $worstCosine  (query: "$worstQuery")');
    print('token length mismatches: $idsMismatch');
    print('avg time per query: ${(totalMs / records.length).toStringAsFixed(1)} ms');
  } catch (e, st) {
    print('ERROR: $e\n$st');
    exit(1);
  }

  // Окно приложения нам не нужно, закрываем процесс.
  exit(0);
}

List<double> _flatten(List<dynamic> x) {
  final out = <double>[];
  for (final v in x) {
    if (v is List) {
      out.addAll(_flatten(v));
    } else {
      out.add((v as num).toDouble());
    }
  }
  return out;
}

double _dot(List<double> a, List<double> b) {
  var s = 0.0;
  for (var i = 0; i < a.length; i++) {
    s += a[i] * b[i];
  }
  return s;
}

double _norm(List<double> a) => math.sqrt(_dot(a, a));