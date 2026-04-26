from classifier.models import ClassifyRequest, ClassifiedFile, ClassifyResponse


def test_classify_request_valid():
    req = ClassifyRequest(
        directory_path="/tmp/book",
        publisher_code="ANP",
        book_code="LIWX",
    )
    assert req.directory_path == "/tmp/book"


def test_classified_file_figure_has_null_filename():
    f = ClassifiedFile(
        original_filename="fig1.tif",
        new_filename=None,
        component_type="figure",
        component_code="FIG",
        component_label="Figure",
        sequence=None,
        classification_method="extension",
        confidence="high",
    )
    assert f.new_filename is None


def test_classify_response_structure():
    resp = ClassifyResponse(
        book_code="LIWX",
        publisher_code="ANP",
        total_files=1,
        classified_files=[],
        unclassified=[],
    )
    assert resp.total_files == 1
