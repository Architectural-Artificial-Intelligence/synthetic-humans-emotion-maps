/**
 * gpt.js
 * Sends perspective images to an OpenAI vision model for PANAS (Positive and
 * Negative Affect Schedule) evaluation.
 */

const fs = require('fs');
const https = require('https');
const crypto = require('crypto');

// OpenAI model used for the evaluation (override with the PANAS_MODEL env var).
const MODEL = process.env.PANAS_MODEL || 'gpt-5.4';

// PANAS items
const PANAS_POSITIVE = [
  'interested', 'excited', 'strong', 'enthusiastic', 'proud',
  'alert', 'inspired', 'determined', 'attentive', 'active'
];
const PANAS_NEGATIVE = [
  'distressed', 'upset', 'guilty', 'scared', 'hostile',
  'irritable', 'ashamed', 'nervous', 'jittery', 'afraid'
];

const PANAS_PROMPT = `You are an expert environmental psychologist conducting a PANAS (Positive and Negative Affect Schedule) assessment of built environments (indoor and outdoor spaces).

Simulate the average results of 20 typical people that look at this image and rate how this environment would make them feel. For each PANAS item, provide an average score from 1 to 5:

Respond with ONLY a valid JSON object in this exact format:
{
  "interested": float <1-5>,
  "excited": float <1-5>,
  "strong":  float <1-5>,
  "enthusiastic": float <1-5>,
  "proud": float <1-5>,
  "alert": float <1-5>,
  "inspired": float <1-5>,
  "determined": float <1-5>,
  "attentive": float <1-5>,
  "active": float <1-5>,
  "distressed": float <1-5>,
  "upset": float <1-5>,
  "guilty": float <1-5>,
  "scared": float <1-5>,
  "hostile": float <1-5>,
  "irritable": float <1-5>,
  "ashamed": float <1-5>,
  "nervous": float <1-5>,
  "jittery": float <1-5>,
  "afraid": float <1-5>,
  "reasoning": "<2-4 sentences explaining which features of the environment led to these scores>"
}`;

/**
 * Evaluate an image with the configured OpenAI model and return PANAS scores.
 * @param {string} imagePath - Path to the image file
 * @param {string} apiKey    - OpenAI API key
 * @returns {object} PANAS scores and computed totals
 */
async function evaluateWithPANAS(imagePath, apiKey) {
  const imageBuffer = fs.readFileSync(imagePath);
  const base64Image = imageBuffer.toString('base64');
  const ext = imagePath.toLowerCase().endsWith('.png') ? 'image/png' : 'image/jpeg';

  const requestBody = JSON.stringify({
    model: MODEL,
    max_completion_tokens: 600,
    messages: [
      {
        role: 'user',
        content: [
          {
            type: 'image_url',
            image_url: {
              url: `data:${ext};base64,${base64Image}`,
              detail: 'low',
            },
          },
          {
            type: 'text',
            text: PANAS_PROMPT,
          },
        ],
      },
    ],
  });

  const { content, model } = await makeRequest(apiKey, requestBody);
  const result = parsePANASResponse(content);
  // provenance: which model actually answered, when, and with which prompt
  result.model = model || MODEL;
  result.timestamp = new Date().toISOString();
  result.prompt_hash = PROMPT_HASH;
  return result;
}

function makeRequest(apiKey, body) {
  return new Promise((resolve, reject) => {
    const options = {
      hostname: 'api.openai.com',
      path: '/v1/chat/completions',
      method: 'POST',
      headers: {
        'Authorization': `Bearer ${apiKey}`,
        'Content-Type': 'application/json',
        'Content-Length': Buffer.byteLength(body),
      },
    };

    const req = https.request(options, (res) => {
      let data = '';
      res.on('data', chunk => data += chunk);
      res.on('end', () => {
        try {
          const parsed = JSON.parse(data);
          if (parsed.error) {
            reject(new Error(`OpenAI API error: ${parsed.error.message}`));
          } else {
            const content = parsed.choices?.[0]?.message?.content || '';
            resolve({ content, model: parsed.model });
          }
        } catch (e) {
          reject(new Error(`Failed to parse API response: ${e.message}`));
        }
      });
    });

    req.on('error', reject);
    req.setTimeout(60000, () => {
      req.destroy();
      reject(new Error('Request timed out'));
    });
    req.write(body);
    req.end();
  });
}

function parsePANASResponse(responseText) {
  // Extract JSON from response
  let jsonStr = responseText.trim();
  const jsonMatch = jsonStr.match(/\{[\s\S]*\}/);
  if (jsonMatch) jsonStr = jsonMatch[0];

  let scores;
  try {
    scores = JSON.parse(jsonStr);
  } catch (e) {
    throw new Error(`Failed to parse GPT PANAS response as JSON: ${responseText.substring(0, 200)}`);
  }

  // Models occasionally write the noun instead of the PANAS adjective
  // (seen: "enthusiasm" for "enthusiastic" in 3 Gemini 3.1 Pro answers). Map it back.
  const ALIASES = { enthusiasm: 'enthusiastic' };
  for (const [alias, item] of Object.entries(ALIASES)) {
    if (scores[item] === undefined && scores[alias] !== undefined) scores[item] = scores[alias];
  }

  // Compute aggregate scores
  const positiveScore = PANAS_POSITIVE.reduce((sum, item) => sum + (scores[item] || 0), 0);
  const negativeScore = PANAS_NEGATIVE.reduce((sum, item) => sum + (scores[item] || 0), 0);

  return {
    // Individual items
    interested: scores.interested,
    excited: scores.excited,
    strong: scores.strong,
    enthusiastic: scores.enthusiastic,
    proud: scores.proud,
    alert: scores.alert,
    inspired: scores.inspired,
    determined: scores.determined,
    attentive: scores.attentive,
    active: scores.active,
    distressed: scores.distressed,
    upset: scores.upset,
    guilty: scores.guilty,
    scared: scores.scared,
    hostile: scores.hostile,
    irritable: scores.irritable,
    ashamed: scores.ashamed,
    nervous: scores.nervous,
    jittery: scores.jittery,
    afraid: scores.afraid,
    // Aggregate PANAS scores
    positive_affect_score: positiveScore,  // range 10–50
    negative_affect_score: negativeScore,  // range 10–50
    net_affect_score: positiveScore - negativeScore,  // range -40 to 40
    brief_description: scores.brief_description || '',
    reasoning: typeof scores.reasoning === 'string' ? scores.reasoning : '',
  };
}

// Short fingerprint of the prompt text, so runs with different prompts can be told apart.
const hashOf = t => crypto.createHash('sha256').update(t).digest('hex').slice(0, 12);
const PROMPT_HASH = hashOf(PANAS_PROMPT);

// Whole-spot conditions: the same prompt, with one sentence saying what the images are.
// "view"  = one perspective view per request (PANAS_PROMPT, unchanged)
// "spot8" = all 8 perspective views of one spot in one request, labelled by direction
// "pano"  = the spot's 360° equirectangular panorama as one image
const ONE_IMAGE = 'look at this image';
const PROMPTS = {
  view: PANAS_PROMPT,
  spot8: 'The 8 images above show one place, photographed from a single standing point: front, right, back and left, then the same four directions looking upward. Each image is labelled with its direction.\n\n'
    + PANAS_PROMPT.replace(ONE_IMAGE, 'look at these images of this place'),
  pano: 'The image above is a 360° equirectangular panorama of one place, taken from a single standing point: the full surroundings are unwrapped into one image, so straight lines near the top and bottom appear curved.\n\n'
    + PANAS_PROMPT.replace(ONE_IMAGE, 'look at this panorama'),
};
if (!PANAS_PROMPT.includes(ONE_IMAGE)) throw new Error('prompt wording changed: update PROMPTS in gpt.js');
const PROMPT_HASHES = Object.fromEntries(Object.entries(PROMPTS).map(([k, t]) => [k, hashOf(t)]));

module.exports = { evaluateWithPANAS, parsePANASResponse, MODEL, PROMPT_HASH, PANAS_PROMPT, PROMPTS, PROMPT_HASHES };
