import 'dart:convert';

import 'package:http/http.dart' as http;

/// Talks to the FastAPI service deployed on Render.
///
/// Replace [baseUrl] with your own deployment URL. Swagger UI lives at
/// "$baseUrl/docs" and the prediction endpoint is "$baseUrl/predict".
class ApiService {
  static const String baseUrl = 'https://jamb-score-api.onrender.com';
  static const String predictPath = '/predict';

  /// POSTs one student record and returns the decoded response body.
  ///
  /// Throws [ApiException] with a readable message when the API rejects the
  /// input (HTTP 422 from the Pydantic constraints) or the request fails.
  static Future<Map<String, dynamic>> predict(Map<String, dynamic> payload) async {
    final uri = Uri.parse('$baseUrl$predictPath');

    late http.Response response;
    try {
      response = await http
          .post(
            uri,
            headers: const {
              'Content-Type': 'application/json',
              'Accept': 'application/json',
            },
            body: jsonEncode(payload),
          )
          .timeout(const Duration(seconds: 60));
    } catch (_) {
      throw ApiException(
        'Could not reach the server. Check your internet connection. '
        'Free Render instances also sleep when idle, so the first request can take up to a minute.',
      );
    }

    final decoded = jsonDecode(response.body);

    if (response.statusCode == 200) {
      return decoded as Map<String, dynamic>;
    }

    if (response.statusCode == 422) {
      final details = decoded['detail'];
      if (details is List && details.isNotEmpty) {
        final messages = details.map((d) {
          final loc = (d['loc'] as List).where((p) => p != 'body').join('.');
          return '$loc: ${d['msg']}';
        }).join('\n');
        throw ApiException('The server rejected these values:\n$messages');
      }
      throw ApiException('Validation failed: $details');
    }

    throw ApiException('Server error ${response.statusCode}: ${response.body}');
  }
}

class ApiException implements Exception {
  ApiException(this.message);
  final String message;

  @override
  String toString() => message;
}
