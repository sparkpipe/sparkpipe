window.SP_CATALOGUE = {
  "items": [
    {
      "id": "sparkpipe",
      "name": "SparkPipe",
      "nameKo": "SparkPipe",
      "publisher": "HYOR AI Tech Ltd.",
      "kind": "engine",
      "summary": "Our inference engine, written in pure C and skl2, with its API and Functions. It drives your fleet's GPUs directly through the base image's open kernel module—with no CUDA runtime or NVIDIA user-space software—runs the open-source models listed on the Fleet List across all the machines of your fleet, and speaks the Anthropic Messages API, the OpenAI Responses API (HTTP and WebSocket) and OpenAI chat completions.",
      "summaryKo": "순수 C와 skl2로 작성한 저희 추론 엔진과 그 API 및 기능. CUDA 런타임이나 NVIDIA 유저스페이스 소프트웨어 없이 기본 이미지의 오픈 커널 모듈로 플릿의 GPU를 직접 구동하며, 플릿 목록에 게시된 오픈소스 모델을 플릿의 모든 장비에서 실행하고, 고객의 도구는 Anthropic Messages API, OpenAI Responses API(HTTP 및 WebSocket), OpenAI chat completions로 엔진을 사용합니다.",
      "license": {
        "name": "Functional Source License 1.1 (ALv2 future license) with an additional permission",
        "nameKo": "Functional Source License 1.1(ALv2 장래 라이선스) 및 추가 허가",
        "texts": [
          "licenses/sparkpipe/LICENSE.txt",
          "licenses/sparkpipe/LICENSE-PERMISSION.txt"
        ]
      },
      "acceptance": true
    },
    {
      "id": "vllm",
      "name": "vLLM",
      "nameKo": "vLLM",
      "publisher": "vLLM project",
      "kind": "engine",
      "summary": "An open-source inference engine published by the vLLM project. It installs the vLLM release from its publisher into your account on all the machines of your fleet. You choose the models it runs and obtain each from its publisher, under its license.",
      "summaryKo": "vLLM 프로젝트가 배포하는 오픈소스 추론 엔진. 그 배포자의 vLLM 릴리스를 플릿의 모든 장비에 있는 고객 계정에 설치합니다. 실행할 모델은 고객이 고르며, 각 모델은 그 배포자로부터 그 라이선스에 따라 받습니다.",
      "license": {
        "name": "Apache License 2.0",
        "nameKo": "Apache License 2.0",
        "texts": [
          "licenses/vllm/LICENSE.txt"
        ]
      },
      "acceptance": false
    },
    {
      "id": "none",
      "name": "Nothing: keep the base image",
      "nameKo": "설치하지 않음: 기본 이미지 유지",
      "publisher": "HYOR AI Tech Ltd.",
      "kind": "none",
      "summary": "Installs nothing. The fleet keeps only our base image and your own working state, and you install what you run yourself.",
      "summaryKo": "아무것도 설치하지 않습니다. 플릿에는 저희 기본 이미지와 고객 자신의 작업 상태만 남으며, 실행할 것은 고객이 직접 설치합니다.",
      "license": null,
      "acceptance": false
    }
  ]
};
