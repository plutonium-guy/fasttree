// Which rows a check is about: the rows set aside in training, or a predicted file that held the
// answers. The same charts and tables serve both; only their words and test ids differ.
import { createContext } from 'preact';

export interface Where {
  /** "the rows set aside" / "the rows of this file", for the middle of a sentence. */
  rows: string;
  /** A sentence saying which rows a table counts. */
  counted: string;
  /** Put before test ids, so that both checks can be on the page at once. */
  prefix: string;
}

export const SET_ASIDE: Where = { rows: 'the rows set aside', counted: 'Rows the model had not seen.', prefix: '' };
export const IN_FILE: Where = { rows: 'the rows of this file', counted: 'The rows of this file that hold an answer.', prefix: 'file-' };

export const WhereContext = createContext<Where>(SET_ASIDE);
