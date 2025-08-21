package com.example.PdfReader.Service;
import com.example.PdfReader.client.OpenAIRestClient;
import com.example.PdfReader.client.model.EmbeddingResponse;
import com.example.PdfReader.exception.ApiException;
import lombok.extern.slf4j.Slf4j;
import org.springframework.http.HttpStatus;
import org.springframework.stereotype.Service;
import java.util.ArrayList;
import java.util.List;

@Slf4j
@Service
public class OpenAIEmbeddingService {

    private final OpenAIRestClient openAIRestClient;

    public OpenAIEmbeddingService(OpenAIRestClient openAIRestClient) {
        this.openAIRestClient = openAIRestClient;
    }

    public List<Double> generateEmbedding(String text) {
        if (text == null || text.trim().isEmpty()) {
            log.warn("[OpenAIEmbeddingService] :: generateEmbedding :: Empty text provided");
            throw new ApiException("Text cannot be empty for embedding generation", HttpStatus.BAD_REQUEST);
        }

        try {
            log.debug("[OpenAIEmbeddingService] :: generateEmbedding :: Processing text of length: {}", text.length());

            EmbeddingResponse response = openAIRestClient.generateEmbedding(text);

            if (response.getData() == null || response.getData().isEmpty()) {
                throw new ApiException("No embedding data received from OpenAI", HttpStatus.INTERNAL_SERVER_ERROR);
            }

            List<Double> embedding = response.getData().get(0).getEmbedding();
            log.debug("[OpenAIEmbeddingService] :: generateEmbedding :: Generated embedding with {} dimensions", embedding.size());

            return embedding;

        } catch (ApiException e) {
            throw e;
        } catch (Exception e) {
            log.error("[OpenAIEmbeddingService] :: generateEmbedding :: Unexpected error", e);
            throw new ApiException("Failed to generate embedding: " + e.getMessage(), HttpStatus.INTERNAL_SERVER_ERROR);
        }
    }

    public List<List<Double>> generateBatchEmbeddings(List<String> texts) {
        if (texts == null || texts.isEmpty()) {
            log.warn("[OpenAIEmbeddingService] :: generateBatchEmbeddings :: Empty text list provided");
            return new ArrayList<>();
        }

        List<List<Double>> allEmbeddings = new ArrayList<>();

        log.info("[OpenAIEmbeddingService] :: generateBatchEmbeddings :: Processing {} texts one by one", texts.size());

        for (int i = 0; i < texts.size(); i++) {
            String text = texts.get(i);

            if (text == null || text.trim().isEmpty()) {
                log.debug("[OpenAIEmbeddingService] :: generateBatchEmbeddings :: Skipping empty text at index {}", i);
                continue;
            }

            try {
                log.debug("[OpenAIEmbeddingService] :: generateBatchEmbeddings :: Processing text {} of {}", i + 1, texts.size());

                List<Double> embedding = generateEmbedding(text);
                allEmbeddings.add(embedding);

                if (i < texts.size() - 1 && texts.size() > 10) {
                    Thread.sleep(100);
                }

            } catch (Exception e) {
                log.error("[OpenAIEmbeddingService] :: generateBatchEmbeddings :: Error processing text at index {}", i, e);
                throw new ApiException("Failed to generate batch embeddings at index " + i + ": " + e.getMessage(),
                        HttpStatus.INTERNAL_SERVER_ERROR);
            }
        }

        log.info("[OpenAIEmbeddingService] :: generateBatchEmbeddings :: Successfully generated {} embeddings", allEmbeddings.size());
        return allEmbeddings;
    }
}