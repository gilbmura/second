import 'package:flutter/material.dart';
import 'package:flutter/services.dart';

import 'api_service.dart';

void main() => runApp(const JambPredictorApp());

class JambPredictorApp extends StatelessWidget {
  const JambPredictorApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'JAMB Score Predictor',
      debugShowCheckedModeBanner: false,
      theme: ThemeData(
        useMaterial3: true,
        colorScheme: ColorScheme.fromSeed(
          seedColor: const Color(0xFF1B6B50),
          brightness: Brightness.light,
        ),
        inputDecorationTheme: const InputDecorationTheme(
          border: OutlineInputBorder(),
          isDense: true,
        ),
      ),
      home: const PredictionPage(),
    );
  }
}

/// Describes one model input: how it is labelled, typed and validated.
/// The API enforces the same rules with Pydantic; validating here too means the
/// user gets instant feedback instead of waiting for a 422.
class FieldSpec {
  const FieldSpec.number({
    required this.key,
    required this.label,
    required this.hint,
    required this.min,
    required this.max,
    this.isInteger = true,
  }) : options = null;

  const FieldSpec.choice({
    required this.key,
    required this.label,
    required this.hint,
    required this.options,
  })  : min = null,
        max = null,
        isInteger = false;

  final String key;
  final String label;
  final String hint;
  final double? min;
  final double? max;
  final bool isInteger;
  final List<String>? options;

  bool get isChoice => options != null;
}

const List<FieldSpec> kFields = [
  FieldSpec.number(
    key: 'Study_Hours_Per_Week',
    label: 'Study hours per week',
    hint: 'Whole number, 0 to 60',
    min: 0,
    max: 60,
  ),
  FieldSpec.number(
    key: 'Attendance_Rate',
    label: 'Attendance rate (%)',
    hint: '0 to 100',
    min: 0,
    max: 100,
    isInteger: false,
  ),
  FieldSpec.number(
    key: 'Teacher_Quality',
    label: 'Teacher quality',
    hint: '1 = poor, 5 = excellent',
    min: 1,
    max: 5,
  ),
  FieldSpec.number(
    key: 'Distance_To_School',
    label: 'Distance to school (km)',
    hint: '0 to 50, decimals allowed',
    min: 0,
    max: 50,
    isInteger: false,
  ),
  FieldSpec.number(
    key: 'Assignments_Completed',
    label: 'Assignments completed',
    hint: 'Whole number, 0 to 10',
    min: 0,
    max: 10,
  ),
  FieldSpec.choice(
    key: 'School_Type',
    label: 'School type',
    hint: 'Public or Private',
    options: ['Public', 'Private'],
  ),
  FieldSpec.choice(
    key: 'School_Location',
    label: 'School location',
    hint: 'Rural or Urban',
    options: ['Rural', 'Urban'],
  ),
  FieldSpec.choice(
    key: 'Extra_Tutorials',
    label: 'Attends extra tutorials',
    hint: 'Yes or No',
    options: ['Yes', 'No'],
  ),
  FieldSpec.choice(
    key: 'Access_To_Learning_Materials',
    label: 'Access to learning materials',
    hint: 'Yes or No',
    options: ['Yes', 'No'],
  ),
  FieldSpec.choice(
    key: 'Parent_Involvement',
    label: 'Parent involvement',
    hint: 'Low, Medium or High',
    options: ['Low', 'Medium', 'High'],
  ),
  FieldSpec.choice(
    key: 'IT_Knowledge',
    label: 'IT knowledge',
    hint: 'Low, Medium or High',
    options: ['Low', 'Medium', 'High'],
  ),
  FieldSpec.choice(
    key: 'Socioeconomic_Status',
    label: 'Socioeconomic status',
    hint: 'Low, Medium or High',
    options: ['Low', 'Medium', 'High'],
  ),
  FieldSpec.choice(
    key: 'Parent_Education_Level',
    label: 'Parent education level',
    hint: 'None, Primary, Secondary or Tertiary',
    options: ['None', 'Primary', 'Secondary', 'Tertiary'],
  ),
];

const Map<String, String> kSample = {
  'Study_Hours_Per_Week': '22',
  'Attendance_Rate': '78',
  'Teacher_Quality': '4',
  'Distance_To_School': '12.4',
  'Assignments_Completed': '2',
  'School_Type': 'Public',
  'School_Location': 'Urban',
  'Extra_Tutorials': 'Yes',
  'Access_To_Learning_Materials': 'Yes',
  'Parent_Involvement': 'High',
  'IT_Knowledge': 'Medium',
  'Socioeconomic_Status': 'Low',
  'Parent_Education_Level': 'Tertiary',
};

class PredictionPage extends StatefulWidget {
  const PredictionPage({super.key});

  @override
  State<PredictionPage> createState() => _PredictionPageState();
}

class _PredictionPageState extends State<PredictionPage> {
  final Map<String, TextEditingController> _controllers = {
    for (final field in kFields) field.key: TextEditingController(),
  };

  bool _loading = false;
  String? _error;
  double? _score;
  String? _band;
  String? _modelUsed;
  double? _typicalError;

  @override
  void dispose() {
    for (final controller in _controllers.values) {
      controller.dispose();
    }
    super.dispose();
  }

  /// Returns null when everything is valid, otherwise a readable message.
  String? _validate() {
    final problems = <String>[];

    for (final field in kFields) {
      final raw = _controllers[field.key]!.text.trim();

      if (raw.isEmpty) {
        problems.add('${field.label} is missing');
        continue;
      }

      if (field.isChoice) {
        if (!field.options!.contains(raw)) {
          problems.add('${field.label} must be one of ${field.options!.join(", ")}');
        }
        continue;
      }

      final value = double.tryParse(raw);
      if (value == null) {
        problems.add('${field.label} must be a number');
      } else if (field.isInteger && value != value.roundToDouble()) {
        problems.add('${field.label} must be a whole number');
      } else if (value < field.min! || value > field.max!) {
        problems.add(
          '${field.label} must be between ${_trim(field.min!)} and ${_trim(field.max!)}',
        );
      }
    }

    return problems.isEmpty ? null : problems.join('\n');
  }

  static String _trim(double v) =>
      v == v.roundToDouble() ? v.toInt().toString() : v.toString();

  Map<String, dynamic> _buildPayload() {
    final payload = <String, dynamic>{};
    for (final field in kFields) {
      final raw = _controllers[field.key]!.text.trim();
      if (field.isChoice) {
        payload[field.key] = raw;
      } else if (field.isInteger) {
        payload[field.key] = int.parse(raw);
      } else {
        payload[field.key] = double.parse(raw);
      }
    }
    return payload;
  }

  Future<void> _predict() async {
    FocusScope.of(context).unfocus();

    final problem = _validate();
    if (problem != null) {
      setState(() {
        _error = problem;
        _score = null;
      });
      return;
    }

    setState(() {
      _loading = true;
      _error = null;
      _score = null;
    });

    try {
      final result = await ApiService.predict(_buildPayload());
      if (!mounted) return;
      setState(() {
        _score = (result['predicted_jamb_score'] as num).toDouble();
        _band = result['band'] as String?;
        _modelUsed = result['model_used'] as String?;
        _typicalError = (result['typical_error'] as num?)?.toDouble();
      });
    } on ApiException catch (e) {
      if (mounted) setState(() => _error = e.message);
    } catch (e) {
      if (mounted) setState(() => _error = 'Unexpected error: $e');
    } finally {
      if (mounted) setState(() => _loading = false);
    }
  }

  void _loadSample() {
    setState(() {
      kSample.forEach((key, value) => _controllers[key]!.text = value);
      _error = null;
      _score = null;
    });
  }

  void _clear() {
    setState(() {
      for (final controller in _controllers.values) {
        controller.clear();
      }
      _error = null;
      _score = null;
    });
  }

  Future<void> _pickOption(FieldSpec field) async {
    final choice = await showModalBottomSheet<String>(
      context: context,
      showDragHandle: true,
      builder: (context) => SafeArea(
        child: Column(
          mainAxisSize: MainAxisSize.min,
          children: [
            Padding(
              padding: const EdgeInsets.only(bottom: 8),
              child: Text(field.label, style: Theme.of(context).textTheme.titleMedium),
            ),
            for (final option in field.options!)
              ListTile(
                title: Text(option),
                trailing: _controllers[field.key]!.text == option
                    ? const Icon(Icons.check)
                    : null,
                onTap: () => Navigator.pop(context, option),
              ),
          ],
        ),
      ),
    );

    if (choice != null && mounted) {
      setState(() => _controllers[field.key]!.text = choice);
    }
  }

  @override
  Widget build(BuildContext context) {
    final scheme = Theme.of(context).colorScheme;

    return Scaffold(
      appBar: AppBar(
        title: const Text('JAMB Score Predictor'),
        backgroundColor: scheme.primaryContainer,
      ),
      body: SafeArea(
        child: ListView(
          padding: const EdgeInsets.fromLTRB(16, 16, 16, 32),
          children: [
            Card(
              color: scheme.primaryContainer,
              elevation: 0,
              child: const Padding(
                padding: EdgeInsets.all(14),
                child: Text(
                  'Enter a student\'s learning conditions to estimate their JAMB score '
                  '(0-400) before the exam.',
                  style: TextStyle(height: 1.35),
                ),
              ),
            ),
            const SizedBox(height: 16),

            _sectionLabel(context, 'Study and school'),
            for (final field in kFields.take(5)) _buildField(field),

            const SizedBox(height: 8),
            _sectionLabel(context, 'School and home background'),
            for (final field in kFields.skip(5)) _buildField(field),

            const SizedBox(height: 20),
            FilledButton.icon(
              onPressed: _loading ? null : _predict,
              icon: _loading
                  ? const SizedBox(
                      width: 18,
                      height: 18,
                      child: CircularProgressIndicator(strokeWidth: 2, color: Colors.white),
                    )
                  : const Icon(Icons.insights),
              label: Text(_loading ? 'Predicting...' : 'Predict'),
              style: FilledButton.styleFrom(
                minimumSize: const Size.fromHeight(52),
                textStyle: const TextStyle(fontSize: 16, fontWeight: FontWeight.w600),
              ),
            ),
            const SizedBox(height: 8),
            Row(
              children: [
                Expanded(
                  child: OutlinedButton(
                    onPressed: _loading ? null : _loadSample,
                    child: const Text('Load sample'),
                  ),
                ),
                const SizedBox(width: 12),
                Expanded(
                  child: OutlinedButton(
                    onPressed: _loading ? null : _clear,
                    child: const Text('Clear'),
                  ),
                ),
              ],
            ),

            const SizedBox(height: 20),
            _buildResultArea(context),
          ],
        ),
      ),
    );
  }

  Widget _sectionLabel(BuildContext context, String text) => Padding(
        padding: const EdgeInsets.only(bottom: 8, top: 4),
        child: Text(
          text.toUpperCase(),
          style: Theme.of(context).textTheme.labelMedium?.copyWith(
                letterSpacing: 1.1,
                color: Theme.of(context).colorScheme.primary,
                fontWeight: FontWeight.w700,
              ),
        ),
      );

  Widget _buildField(FieldSpec field) {
    return Padding(
      padding: const EdgeInsets.only(bottom: 12),
      child: TextField(
        controller: _controllers[field.key],
        readOnly: field.isChoice,
        onTap: field.isChoice ? () => _pickOption(field) : null,
        keyboardType: field.isChoice
            ? TextInputType.none
            : TextInputType.numberWithOptions(decimal: !field.isInteger),
        inputFormatters: field.isChoice
            ? null
            : [
                FilteringTextInputFormatter.allow(
                  field.isInteger ? RegExp(r'[0-9]') : RegExp(r'[0-9.]'),
                ),
              ],
        decoration: InputDecoration(
          labelText: field.label,
          helperText: field.hint,
          suffixIcon: field.isChoice ? const Icon(Icons.arrow_drop_down) : null,
        ),
      ),
    );
  }

  Widget _buildResultArea(BuildContext context) {
    final scheme = Theme.of(context).colorScheme;

    if (_error != null) {
      return Card(
        color: scheme.errorContainer,
        child: Padding(
          padding: const EdgeInsets.all(16),
          child: Row(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              Icon(Icons.error_outline, color: scheme.onErrorContainer),
              const SizedBox(width: 12),
              Expanded(
                child: Text(
                  _error!,
                  style: TextStyle(color: scheme.onErrorContainer, height: 1.4),
                ),
              ),
            ],
          ),
        ),
      );
    }

    if (_score == null) {
      return Card(
        color: scheme.surfaceContainerHighest,
        child: const Padding(
          padding: EdgeInsets.all(20),
          child: Center(
            child: Text(
              'The predicted score will appear here.',
              textAlign: TextAlign.center,
            ),
          ),
        ),
      );
    }

    return Card(
      color: scheme.secondaryContainer,
      child: Padding(
        padding: const EdgeInsets.all(20),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            const Text('Predicted JAMB score'),
            const SizedBox(height: 6),
            Text(
              _score!.toStringAsFixed(1),
              style: TextStyle(
                fontSize: 44,
                fontWeight: FontWeight.bold,
                color: scheme.onSecondaryContainer,
              ),
            ),
            const Text('out of 400'),
            if (_band != null) ...[
              const Divider(height: 26),
              Text(_band!, style: const TextStyle(fontWeight: FontWeight.w600, height: 1.35)),
            ],
            if (_typicalError != null || _modelUsed != null) ...[
              const SizedBox(height: 10),
              Text(
                'Model: ${_modelUsed ?? "n/a"}   Typical error: '
                '${_typicalError?.toStringAsFixed(1) ?? "n/a"} points',
                style: const TextStyle(fontSize: 12),
              ),
            ],
          ],
        ),
      ),
    );
  }
}
