package barkov

const BEGIN = "</BEGIN/>"
const SEP = "</SEP/>"
const END = "</END/>"

// Edge is one possible next token and its cumulative weight within Choices()
type Edge[T comparable] struct {
	Token     T
	CumWeight uint32
}

// Walk allows you to walk states, see choices and probabilities at each step
// The slice returned by Choices is read-only and valid until the next Advance
type Walk[T comparable] interface {
	Choices() ([]Edge[T], error)
	Advance(i int)
}

type Transitioner[T comparable] interface {
	Sentinels() Sentinels[T]
	Start(seed []T) (Walk[T], error)
}

type errorCause string

func (e errorCause) Error() string {
	return string(e)
}

const ErrStateNotFound = errorCause("state does not exist in model")
const ErrSentenceTooShort = errorCause("generated sentence too short")
const ErrSentenceFailedValidation = errorCause("sentence failed validation")
const ErrGenerationTimeout = errorCause("sentence generation timed out")
const ErrInsufficientSupport = errorCause("insufficient context support")
