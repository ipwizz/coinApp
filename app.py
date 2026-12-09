import base64
import math
import time
from pathlib import Path

import numpy as np
import streamlit as st

from coin_classifier import classify_coins
from coin_vision import decode_image, detect_circle_candidates, draw_circle_candidates
from diff_vision import (
    DifferenceRegion,
    analyze_differences,
    find_region_at_point,
    map_comparison_point_to_reference,
)


PROJECT_ROOT = Path(__file__).parent
SAMPLE_IMAGE_DIR = PROJECT_ROOT / "sample_images" / "coins"
DIFF_IMAGE_DIR = PROJECT_ROOT / "sample_images" / "diff"
DENOMINATIONS = (10, 50, 100, 500)
DIFF_PAIRS = ("diff_01", "diff_02")
GAME_STATE_KEY = "diff_game_state"
GAME_ROUND_KEY = "diff_game_round"


_GAME_IMAGE_COMPONENT = st.components.v2.component(
    "coin_app.game_image",
    html="""
<div class="game-pair">
  <section class="game-panel" data-side="a">
    <p class="game-panel-label">그림 A</p>
    <div class="game-image"><img alt="그림 A"><svg aria-hidden="true"></svg></div>
  </section>
  <section class="game-panel" data-side="b">
    <p class="game-panel-label">그림 B</p>
    <div class="game-image"><img alt="그림 B"><svg aria-hidden="true"></svg></div>
  </section>
</div>
""",
    css="""
.game-pair {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 0.75rem;
}
.game-panel {
  min-width: 0;
}
.game-panel-label {
  margin: 0 0 0.35rem;
  font-weight: 600;
}
.game-image {
  position: relative;
  width: 100%;
}
.game-image img {
  display: block;
  width: 100%;
  height: auto;
  cursor: crosshair;
  user-select: none;
}
.game-image svg {
  position: absolute;
  inset: 0;
  width: 100%;
  height: 100%;
  pointer-events: none;
}
""",
    js="""\
export default function (component) {
  const { data, parentElement, setTriggerValue } = component;
  const root = parentElement.querySelector(".game-pair");

  for (const side of ["a", "b"]) {
    const panel = root.querySelector(`[data-side="${side}"]`);
    const image = panel.querySelector("img");
    const overlay = panel.querySelector("svg");
    const imageKey = `${data.image_key}:${side}`;

    if (image.dataset.imageKey !== imageKey) {
      image.src = `data:image/png;base64,${data[`image_${side}_base64`]}`;
      image.dataset.imageKey = imageKey;
    }
    image.alt = `그림 ${side.toUpperCase()}`;
    overlay.setAttribute("viewBox", `0 0 ${data.width} ${data.height}`);
    overlay.setAttribute("preserveAspectRatio", "none");
    overlay.innerHTML = (data.markers || [])
      .filter((marker) => marker.side === side)
      .map((marker) => {
        const color = marker.correct ? "#19a65a" : "#e34242";
        return `<circle cx="${marker.x}" cy="${marker.y}" r="11"
          fill="${color}" fill-opacity="0.35" stroke="${color}" stroke-width="3"/>`;
      })
      .join("");

    image.onclick = (event) => {
      if (!data.interactive) return;
      const bounds = image.getBoundingClientRect();
      const x = Math.floor((event.clientX - bounds.left) * data.width / bounds.width);
      const y = Math.floor((event.clientY - bounds.top) * data.height / bounds.height);
      setTriggerValue("clicked", {
        side,
        x,
        y,
        id: `${Date.now()}-${Math.random()}`,
      });
    };
  }
}
""",
)


@st.cache_data(show_spinner=False)
def _load_game_images(
    pair: str,
) -> tuple[str, str, int, int, list[DifferenceRegion], np.ndarray]:
    if pair not in DIFF_PAIRS:
        raise ValueError("지원하지 않는 그림 쌍입니다.")

    reference_bytes = (DIFF_IMAGE_DIR / f"{pair}_a.png").read_bytes()
    comparison_bytes = (DIFF_IMAGE_DIR / f"{pair}_b.png").read_bytes()
    reference = decode_image(reference_bytes)
    comparison = decode_image(comparison_bytes)
    analysis = analyze_differences(reference, comparison)
    if len(analysis.regions) != 5:
        raise ValueError(
            f"차이 영역을 5개 찾아야 하지만 {len(analysis.regions)}개를 찾았습니다."
        )

    return (
        base64.b64encode(reference_bytes).decode("ascii"),
        base64.b64encode(comparison_bytes).decode("ascii"),
        reference.shape[1],
        reference.shape[0],
        list(analysis.regions),
        analysis.comparison_to_reference,
    )


@st.fragment(run_every="1s")
def _render_difference_game() -> None:
    st.subheader("틀린 그림 찾기")
    st.caption("각 라운드는 60초입니다. 나란히 표시된 두 그림 중 다른 위치를 클릭하세요.")
    selected_pair = st.selectbox(
        "그림 쌍",
        DIFF_PAIRS,
        format_func=lambda pair: pair.replace("_", " "),
        key="diff_pair_choice",
    )

    game_state = st.session_state.get(GAME_STATE_KEY)
    if game_state is not None and game_state["pair"] != selected_pair:
        game_state = None
        st.session_state[GAME_STATE_KEY] = None

    if st.button("라운드 시작 / 다시 시작", key="diff_game_start"):
        round_number = st.session_state.get(GAME_ROUND_KEY, 0) + 1
        st.session_state[GAME_ROUND_KEY] = round_number
        game_state = {
            "pair": selected_pair,
            "started_at": time.monotonic(),
            "found": [],
            "markers": [],
            "feedback": "",
            "feedback_kind": "",
            "last_event_id": None,
            "finished": False,
            "remaining_at_end": None,
            "round_number": round_number,
        }
        st.session_state[GAME_STATE_KEY] = game_state

    if game_state is None:
        st.info("그림 쌍을 선택하고 라운드를 시작하세요.")
        return

    try:
        (
            image_a_base64,
            image_b_base64,
            image_width,
            image_height,
            regions,
            comparison_to_reference,
        ) = _load_game_images(selected_pair)
    except (OSError, ValueError) as error:
        st.error(f"게임 사진을 준비할 수 없습니다: {error}")
        return

    if game_state["finished"]:
        remaining = game_state["remaining_at_end"] or 0
    else:
        remaining = max(
            0,
            math.ceil(60 - (time.monotonic() - game_state["started_at"])),
        )
        if remaining == 0:
            game_state["finished"] = True
            game_state["remaining_at_end"] = 0
            game_state["feedback"] = "시간이 끝났습니다."
            game_state["feedback_kind"] = "timeout"

    st.metric("남은 시간", f"{remaining}초")
    st.caption(f"찾은 차이: {len(game_state['found'])}/{len(regions)}")

    component_result = _GAME_IMAGE_COMPONENT(
        key=f"diff_game_image_{game_state['round_number']}",
        data={
            "image_a_base64": image_a_base64,
            "image_b_base64": image_b_base64,
            "image_key": f"{selected_pair}:{game_state['round_number']}",
            "width": image_width,
            "height": image_height,
            "interactive": not game_state["finished"],
            "markers": game_state["markers"],
        },
        on_clicked_change=lambda: None,
    )
    click = component_result.clicked
    if (
        not game_state["finished"]
        and isinstance(click, dict)
        and click.get("id") != game_state["last_event_id"]
    ):
        game_state["last_event_id"] = click.get("id")
        side = click.get("side")
        x = click.get("x")
        y = click.get("y")
        if (
            side in {"a", "b"}
            and isinstance(x, int)
            and isinstance(y, int)
            and 0 <= x < image_width
            and 0 <= y < image_height
        ):
            reference_x, reference_y = (
                map_comparison_point_to_reference(
                    x, y, comparison_to_reference
                )
                if side == "b"
                else (x, y)
            )
            region_index = find_region_at_point(
                regions, reference_x, reference_y
            )
            if region_index is None:
                game_state["feedback"] = "다른 곳이에요. 다시 찾아보세요."
                game_state["feedback_kind"] = "wrong"
                game_state["markers"].append(
                    {"x": x, "y": y, "side": side, "correct": False}
                )
            elif region_index in game_state["found"]:
                game_state["feedback"] = "이미 찾은 차이입니다."
                game_state["feedback_kind"] = "already_found"
            else:
                game_state["found"].append(region_index)
                game_state["feedback"] = "정답! 다른 곳을 더 찾아보세요."
                game_state["feedback_kind"] = "correct"
                game_state["markers"].append(
                    {"x": x, "y": y, "side": side, "correct": True}
                )
                if len(game_state["found"]) == len(regions):
                    game_state["finished"] = True
                    game_state["remaining_at_end"] = remaining
                    game_state["feedback"] = "정답입니다! 모든 차이를 찾았습니다."
                    game_state["feedback_kind"] = "complete"
        else:
            game_state["feedback"] = "클릭 위치를 읽지 못했습니다. 다시 클릭해 주세요."
            game_state["feedback_kind"] = "wrong"
        st.session_state[GAME_STATE_KEY] = game_state

    feedback = game_state["feedback"]
    if feedback:
        if game_state["feedback_kind"] in {"correct", "complete"}:
            st.success(feedback)
        elif game_state["feedback_kind"] == "timeout":
            st.warning(feedback)
        else:
            st.info(feedback)

    if game_state["finished"] and game_state["feedback_kind"] != "complete":
        st.info(f"이번 라운드에서 {len(game_state['found'])}개를 찾았습니다.")


st.set_page_config(page_title="한국 동전 영상 처리", page_icon="🪙")
st.title("한국 동전 인식과 틀린 그림 찾기")
st.caption("동전 인식과 영상 처리 기반 틀린 그림 찾기 게임")
st.info(
    "로컬 실행 기준: 사진은 이 컴퓨터의 앱 프로세스 메모리에서만 처리하며 "
    "파일로 저장하거나 외부로 전송하지 않습니다."
)

coin_tab, game_tab = st.tabs(["동전 합계", "틀린 그림 찾기"])

with coin_tab:
    st.caption("딥러닝 없이 OpenCV 영상 처리로 동전을 찾아 합계를 계산합니다.")
    input_method = st.radio(
        "사진 가져오기",
        ("예제 사진", "파일 업로드", "카메라"),
        horizontal=True,
    )

    image_bytes: bytes | None = None
    image_name = ""
    input_error: str | None = None

    if input_method == "예제 사진":
        sample_paths = sorted(SAMPLE_IMAGE_DIR.glob("*.png"))
        if not sample_paths:
            st.error(f"예제 사진을 찾을 수 없습니다: {SAMPLE_IMAGE_DIR}")
        else:
            selected_path = st.selectbox(
                "분석할 예제",
                sample_paths,
                format_func=lambda path: path.name,
            )
            image_bytes = selected_path.read_bytes()
            image_name = selected_path.name
    elif input_method == "파일 업로드":
        uploaded_file = st.file_uploader("PNG 또는 JPEG 사진 선택")
        if uploaded_file is not None:
            if Path(uploaded_file.name).suffix.lower() not in {
                ".png",
                ".jpg",
                ".jpeg",
            }:
                input_error = "PNG 또는 JPEG 형식의 사진만 업로드할 수 있습니다."
            else:
                image_bytes = uploaded_file.getvalue()
                image_name = uploaded_file.name
    else:
        camera_photo = st.camera_input("동전 사진 촬영")
        if camera_photo is not None:
            image_bytes = camera_photo.getvalue()
            image_name = "카메라 사진"

    if input_error is not None:
        st.error(input_error)
    elif image_bytes is None:
        st.caption("사진을 선택하면 검출 결과와 합계가 여기에 표시됩니다.")
    else:
        try:
            image = decode_image(image_bytes)
        except ValueError as error:
            st.error(str(error))
        else:
            candidates = detect_circle_candidates(image)
            summary = classify_coins(image, candidates)
            annotated = draw_circle_candidates(image, candidates)

            st.subheader(image_name)
            st.image(annotated, channels="BGR", width="stretch")

            if not candidates:
                st.warning(
                    "동전 후보를 찾지 못했습니다. 사진을 바꾸거나 더 가까이 촬영해 주세요."
                )

            st.metric("합계 금액", f"{summary.total_won:,}원")
            rows = [
                {
                    "액면": f"{denomination}원",
                    "개수": summary.counts[denomination],
                    "소계": f"{denomination * summary.counts[denomination]:,}원",
                }
                for denomination in DENOMINATIONS
            ]
            st.table(rows)

            calculation = " + ".join(
                f"{summary.counts[denomination]} × {denomination}원"
                for denomination in DENOMINATIONS
            )
            st.caption(f"계산: {calculation} = {summary.total_won:,}원")

            review_candidates = [
                item.candidate
                for item in summary.detections
                if item.needs_review
            ]
            if review_candidates:
                positions = ", ".join(
                    f"({candidate.center_x}, {candidate.center_y})"
                    for candidate in review_candidates
                )
                st.warning(
                    "분류가 모호한 후보가 있습니다. 사진에서 표시된 동전을 확인해 주세요: "
                    f"{positions}"
                )

with game_tab:
    _render_difference_game()
