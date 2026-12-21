import 'dart:convert';
import 'dart:io';

import 'package:dart_sentencepiece_tokenizer/dart_sentencepiece_tokenizer.dart';
import 'package:flutter/foundation.dart' show listEquals;
import 'package:flutter_test/flutter_test.dart';

void main() {
  test('Dart tokenizer ids match Python reference', () async {
    // Read tools/reference.json and jsonDecode it

    var file = File('tools/reference.json');

    var text = await file.readAsString();

    var records = jsonDecode(text) as List; 

    print(records.length);
    print(records[0]['query']);

    // Load tokenazer from assets/model/tokenizer.json
    final tokenizer = await HuggingFaceTokenizerLoader.fromJsonFile('assets/model/tokenizer.json');

    var matched = 0;
    var shown = 0;
    for (final r in records) {
      final query = r['query'] as String;
      final actual = List<int>.from(tokenizer.encode('query: $query').ids);
      final expected = List<int>.from(r['ids'] as List);

      if(listEquals(actual, expected)) {
        matched ++;
      } else if (shown < 3) {
        shown ++;
        print('MISMATCH: "$query"');
        print('  Python: $expected');
        print('  Dart:   $actual');
      }
    }
    print('$matched из ${records.length} совпали');
    expect(matched, records.length);
    
  });
}